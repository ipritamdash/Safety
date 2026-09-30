"""engine_serve.py — serve the CURRENT model on LMDeploy's dLLM engine and measure quality + speed.

WHAT THIS ANSWERS. Two things the reference decode loop cannot:
  1. Does the trained model still produce the same error rate when served by a real inference
     engine (KV-cache, CUDA graphs, block-causal attention) rather than our naive recompute loop?
  2. How fast is it, in RTF (real-time factor = compute seconds / audio seconds) and in
     throughput under concurrency? The pipeline document currently records "no speed claim is
     established" because no engine measurement exists for this model.

WHY TWO SEPARATE IMAGES. lmdeploy 0.14 requires numpy>=2 and transformers>=4.56, while the
decode environment pins numpy<2 and the SDAR remote modeling code is pinned to the transformers
version the model was trained under. Neither conflict is resolvable in one image, and the split
follows the real dependency boundary: the merge needs SDAR's remote code, the serve path uses
LMDeploy's own SDAR implementation and never imports it.

WHAT DIFFERS FROM engine/serve_lmdeploy.py (the earlier LOCAL script). That script is wired to a
previous chain and would silently produce a wrong number if pointed at this one:
  * adapter_stride: it hardcodes 2. THIS CHAIN IS STRIDE 1. Conv1d stride is a FORWARD argument,
    not a weight shape, so a stride-1 checkpoint loads into a stride-2 Adapter with
    strict=True and NO ERROR -- and then emits a HALF-LENGTH audio prefix. Verified locally:
    160 frames -> 80. That is the single most dangerous failure mode here, because it degrades
    WER silently and the natural reading would be "the engine costs quality".
  * adapter checkpoint, LoRA checkpoint, and eval set are all parameters here, never defaults.
  * it evaluated dev-300; this evaluates FULL test-clean, asserting completeness.

ENTRYPOINTS
  merge    -- fold the LoRA into the base weights, write an HF dir to the volume, self-validate
  serve    -- decode a full set on the engine at a given block length, report WER + RTF
  run_all  -- merge once, then serve at each requested block length

Throughput here is SINGLE-STREAM (RTF, clips/s, tok/s). A concurrency sweep would show the
engine's real advantage, since batching is where KV-cache reuse pays off, but it is a separate
measurement and is not run by this app.
"""
import os
import modal

# TWO IMAGES, because the two jobs genuinely need different transformers versions and forcing
# them together fails to resolve:
#     lmdeploy 0.14.0 requires transformers >= 4.56.0
#     SDAR's REMOTE modeling code is pinned here at the version the model was trained under
# The split is not a workaround, it follows the actual dependency boundary:
#   * merge  loads SDAR's remote modeling code (load_patched_sdar) -> training-era transformers
#   * serve  uses LMDEPLOY'S OWN SDAR implementation and never imports the remote code, so it
#            only needs a tokenizer and the pure-torch Adapter -> lmdeploy's own transformers
# Pinning one image to satisfy both would silently run the merge under a transformers version
# the remote modeling code was never tested against.
img_merge = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.53.3", "peft>=0.11", "einops",
                 "safetensors", "accelerate", "sentencepiece", "huggingface_hub>=0.23")
    .add_local_python_source("qwen_sdar")
)
img_serve = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("lmdeploy==0.14.0", "einops", "safetensors", "accelerate",
                 "sentencepiece", "jiwer==4.0.0", "whisper_normalizer==0.1.15")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-engine")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

_GPU = os.environ.get("SDAR_GPU", "A100")

MASK_ID = 151669
EOS_IDS = (151643, 151645)
PLACEHOLDER = 0          # non-mask token id for prefix positions; embeddings overwrite these
# Default only. Every entrypoint takes an explicit path, because merging a second candidate into
# this directory would overwrite the first with no warning and the next decode would silently
# serve the wrong weights.
MERGED = "/data/engine_merged_cand10"


# ---------------------------------------------------------------------------------------------
# NO GPU: merging is weight arithmetic (W += scaling * B @ A) plus a state-dict write. Renting an
# accelerator for it would be pure waste.
@app.function(image=img_merge, timeout=3600, volumes={"/data": vol}, memory=32768)
def merge(lora_ckpt: str, out_dir: str = MERGED, sdar_variant: str = "b4"):
    """Fold LoRA into the base weights -> a standard HF dir any engine can load.

    Merged in bf16 ON PURPOSE: the reference decode runs the model in bf16 with LoRA as separate
    bf16 modules, so folding in bf16 reproduces that exact inference path rather than a
    higher-precision approximation of it.

    SELF-VALIDATED at the weight level: for one LoRA-wrapped linear we check
    W_merged - W_base == scaling * (B @ A) within bf16 tolerance, and we check that lm_head --
    which is NOT a LoRA target -- comes out bit-identical. A merge that silently no-ops would
    otherwise look like a successful run and produce base-model WER.
    """
    import torch, json, shutil
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                SDAR_REPO, SDAR_REVISION)

    assert sdar_variant in ("b4", "b32"), f"unknown sdar_variant {sdar_variant!r}"
    _repo, _rev = ((SDAR_REPO, SDAR_REVISION) if sdar_variant == "b32"
                   else (SDAR_REPO_B4, SDAR_REVISION_B4))
    print(f"[merge] base {_repo} @ {_rev[:8]}", flush=True)
    model, tok = load_patched_sdar(device="cpu", dtype=torch.bfloat16,
                                   repo=_repo, revision=_rev)
    model.requires_grad_(False)
    lm_head_ref = model.get_output_embeddings().weight.detach().clone()

    st = torch.load(lora_ckpt, weights_only=False, map_location="cpu")
    # rank/alpha FROM THE CHECKPOINT, never hardcoded (2026-08-12): averaged and
    # interpolated artifacts are rank N*16 by construction (exact block-concat), so a
    # hardcoded r=16 raises a shape-mismatch wall. Same fix as paired400.decode.
    _rc = st.get("run_config") or st.get("objective") or {}
    # alpha MUST be explicit for any modern artifact: a missing alpha silently defaults to
    # 32, giving scaling 0.25 instead of 2 on a rank-128 checkpoint — shapes load, merge
    # succeeds, WER is quietly wrong, and the probe check below cannot catch it (it derives
    # its expectation from the same wrong scaling). Review aff035e finding 1.
    assert "lora_r" in _rc and "lora_alpha" in _rc, (
        f"{lora_ckpt}: run_config/objective must record lora_r AND lora_alpha "
        f"(got keys {sorted(_rc)})")
    _r, _al = int(_rc.get("lora_r", 16)), int(_rc.get("lora_alpha", 32))
    print(f"[merge] LoRA config from checkpoint: r={_r} alpha={_al}", flush=True)
    cfg = LoraConfig(r=_r, lora_alpha=_al, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    # provenance guard: a b32-trained LoRA merged into the b4 base (or vice versa) would
    # produce a plausible-looking dir that decodes garbage. Checkpoints that record their
    # variant must match; older b4-era checkpoints predate the key and default to b4.
    _ck_var = ((st.get("run_config") or {}).get("sdar_variant")
               or st.get("objective", {}).get("sdar_variant", "b4"))
    assert _ck_var == sdar_variant, (
        f"LoRA checkpoint was trained on {_ck_var!r} but merge requested {sdar_variant!r}")
    _pre_probe = {k: v.detach().clone() for k, v in model.named_parameters()
                  if "lora_" in k}
    res = set_peft_model_state_dict(model, st["lora"])
    assert not getattr(res, "unexpected_keys", []), f"LoRA load: {res.unexpected_keys[:5]}"
    # a PARTIAL load passes every other assertion here (the probe samples one module and
    # breaks) — count how many tensors actually moved. Review aff035e finding 1.
    _moved = sum(1 for k, v in model.named_parameters()
                 if k in _pre_probe and not torch.equal(v.detach(), _pre_probe[k]))
    assert _moved >= len(_pre_probe) // 2, (
        f"LoRA load moved only {_moved}/{len(_pre_probe)} tensors — partial load")
    del _pre_probe
    print(f"[merge] loaded {lora_ckpt} (epoch {st.get('epoch')}, dev_ce {st.get('dev_ce')})",
          flush=True)

    # capture the expected delta for one probe module BEFORE merging
    probe, W_base, expect = None, None, None
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            A = mod.lora_A["default"].weight.detach().float()
            B = mod.lora_B["default"].weight.detach().float()
            scaling = mod.scaling["default"]
            probe = name.replace("base_model.model.", "").replace(".base_layer", "")
            W_base = mod.base_layer.weight.detach().float().clone()
            expect = scaling * (B @ A)
            break
    assert probe is not None, "no LoRA-wrapped linear found -- merge would be a no-op"

    merged = model.merge_and_unload()
    merged.eval()

    # VALIDATE 1: the probe weight moved by scaling*(B@A).
    #
    # NOT by max|Δ - expected| / max|expected|. That test is dominated by CATASTROPHIC
    # CANCELLATION, not by merge error: both weights are stored in bf16 (~8 mantissa bits), so
    # the rounding of the stored SUM is |W|·2^-8, and when the LoRA delta is small relative to
    # the weight that rounding is a large fraction of the delta. It measured 0.10 on a correct
    # merge, which says nothing about whether the merge worked.
    #
    # COSINE is the right test: it is invariant to the magnitude of the rounding noise and goes
    # to 1 only if the applied delta points where scaling*(B@A) points. A no-op merge gives ~0,
    # a wrong-scaling merge still gives ~1 on cosine, so the relative-norm ratio is checked too.
    got = dict(merged.named_parameters())[probe + ".weight"].detach().float()
    delta = (got - W_base)
    cos = torch.nn.functional.cosine_similarity(
        delta.flatten().unsqueeze(0), expect.flatten().unsqueeze(0)).item()
    ratio = delta.norm().item() / max(expect.norm().item(), 1e-9)
    ulp_frac = (W_base.abs().max().item() * 2 ** -8) / max(expect.abs().max().item(), 1e-9)
    print(f"[merge] probe {probe}: cos(Δ, scaling·BA) = {cos:.4f} | "
          f"‖Δ‖/‖expected‖ = {ratio:.4f} | bf16 ulp is {ulp_frac:.2%} of the delta", flush=True)
    assert cos > 0.99, f"merge delta points the wrong way: cos {cos:.4f} (no-op merge gives ~0)"
    assert 0.9 < ratio < 1.1, f"merge delta has the wrong magnitude: ratio {ratio:.4f}"

    # VALIDATE 2: lm_head is not a LoRA target and must be untouched
    lm_now = merged.get_output_embeddings().weight.detach()
    assert torch.equal(lm_now, lm_head_ref), "lm_head changed -- merge touched a non-target"
    print("[merge] lm_head bit-identical (not a LoRA target) OK", flush=True)

    # Greedy decoding: the stock generation_config samples, which would break parity.
    gc = merged.generation_config
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    if getattr(merged.config, "pad_token_id", None) is None:
        merged.config.pad_token_id = EOS_IDS[0]     # LMDeploy's builder requires this

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    merged.save_pretrained(out_dir, safe_serialization=True)
    # provenance marker (review aff035e finding 3): serve() must be able to
    # prove the merged dir matches the adapter/LoRA it is served with —
    # a b4-merged dir + b32 adapter yields a plausible, unflagged number.
    import hashlib, json as _json
    _h = hashlib.sha256()
    with open(lora_ckpt, 'rb') as _f:
        for _c in iter(lambda: _f.read(1 << 22), b''):
            _h.update(_c)
    _json.dump({'lora_ckpt': lora_ckpt, 'lora_sha256': _h.hexdigest(),
                'sdar_variant': sdar_variant, 'repo': _repo, 'revision': _rev,
                'lora_r': _r, 'lora_alpha': _al},
               open(os.path.join(out_dir, 'merge_provenance.json'), 'w'), indent=1)
    print('[merge] wrote merge_provenance.json', flush=True)
    tok.save_pretrained(out_dir)
    vol.commit()
    files = sorted(os.listdir(out_dir))
    print(f"[merge] wrote {out_dir}: {files}", flush=True)
    return {"out_dir": out_dir, "lora_epoch": st.get("epoch"), "probe": probe,
            "merge_cos": cos, "merge_norm_ratio": ratio, "files": files}


# ---------------------------------------------------------------------------------------------
def _adapter_and_prefix(adapter_ckpt, model_dir, bl, stride):
    """Build the audio adapter and a prefix-embedding function. Runs OUTSIDE the engine."""
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    nl_id = tok.encode("\n")[-1]
    W = None
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                for k in f.keys():
                    if k.endswith("embed_tokens.weight"):
                        W = f.get_tensor(k).float(); break
        if W is not None:
            break
    assert W is not None, "embed_tokens.weight not found in the merged dir"
    rms, nl_e = measure_embedding_rms(W), W[nl_id].clone()

    st = torch.load(adapter_ckpt, weights_only=False, map_location="cpu")
    src_stride = st.get("adapter_stride")
    # HARD GUARD. A stride mismatch loads cleanly and silently halves the prefix (see module
    # docstring). Refuse rather than produce a plausible wrong number.
    assert src_stride == stride, (
        f"adapter_stride mismatch: checkpoint says {src_stride}, serving with {stride}. "
        f"This loads WITHOUT error and emits a {'half' if stride == 2 else 'double'}-length "
        f"prefix. Pass --stride {src_stride}.")
    kind = st.get("adapter_kind", "conv")
    adapter = Adapter(in_dim=1024, out_dim=W.shape[1], stride=stride,
                      target_rms=rms, adapter_kind=kind).float().eval()
    adapter.load_state_dict(st["adapter"])
    print(f"[serve] adapter {adapter_ckpt} (ep {st.get('epoch')}, kind={kind}, "
          f"stride={src_stride}) | embedding rms {rms:.4f}", flush=True)

    def prefix_embeds(feats):
        with torch.no_grad():
            h = adapter(feats.float())
        pad = (-h.shape[0]) % bl
        if pad:                       # engine-mandated %BL padding, with the newline embedding
            h = torch.cat([h, nl_e[None].repeat(pad, 1)], dim=0)
        return h.float().numpy()

    return tok, prefix_embeds


@app.function(image=img_serve, gpu=_GPU, timeout=7200, volumes={"/data": vol}, memory=32768)
def serve(adapter_ckpt: str, expect_n: int = 0, bl: int = 4, stride: int = 1,
          source: str = "testclean",
          n: int = 0, max_new: int = 160, model_dir: str = MERGED, tag: str = "",
          steps: int = 4, thr: float = 0.95, stratified: bool = False,
          strategy: str = "sequential"):
    # DEFAULT CHANGED 2026-08-04 after the 50-arm sweep + full-dev confirmation + one test
    # decode: b4/s4/t0.95/sequential = 4.62 dev-clean, 4.78 test-clean, 0 severe, 7.0x (A100).
    # The old default (b2, dynamic) is strictly dominated and read 5.00 on test-clean.
    """Decode a full set on the engine and report WER + RTF.

    Decode config is set to match the reference loop exactly:
      unmasking=low_confidence_dynamic, confidence_threshold=0.95, denoising_steps=4,
      block_length=bl, greedy.
    """
    import torch, json, time, asyncio
    from lmdeploy import PytorchEngineConfig, GenerationConfig
    from lmdeploy.pytorch.engine import Engine
    from lmdeploy.pytorch.messages import InputEmbeddings, SamplingParam
    from lmdeploy.pytorch.engine.request import RequestType
    from lmdeploy.messages import ResponseType

    # The merge ran in a DIFFERENT container. Without reload this one may not see the merged dir
    # at all, or may see a partially-visible copy -- a confusing failure at model load.
    vol.reload()
    assert os.path.isdir(model_dir), (
        f"{model_dir} not on the volume. Run the merge entrypoint first.")
    # review aff035e finding 3: bind the merged dir to THIS adapter's base variant.
    _pv = os.path.join(model_dir, 'merge_provenance.json')
    if os.path.exists(_pv):
        import json as _json
        _p = _json.load(open(_pv))
        _ast_var = torch.load(adapter_ckpt, weights_only=False,
                              map_location='cpu').get('sdar_variant')
        assert _ast_var is None or _p.get('sdar_variant') == _ast_var, (
            f"merged dir is {_p.get('sdar_variant')} but adapter is {_ast_var}")
        print(f"[serve] provenance OK: {_p.get('sdar_variant')} "
              f"lora={_p.get('lora_ckpt')} r={_p.get('lora_r')}", flush=True)
    else:
        print('[serve] WARNING: merged dir has no provenance marker (pre-fix merge)',
              flush=True)

    tok, prefix_embeds = _adapter_and_prefix(adapter_ckpt, model_dir, bl, stride)

    feats_file = {"testclean": "/data/test_clean_feats.pt",
                  "testother": "/data/test_other_feats.pt",
                  "fleurs": "/data/test_fleurs_feats.pt",
                  "devclean": "/data/dev_clean_feats.pt"}[source]
    clips = torch.load(feats_file, weights_only=False, map_location="cpu")
    n_available = len(clips)
    if n and stratified:
        # round-robin across speakers -> a stratified slice, same recipe as the trainer's
        # dev-clean slice. first-n on a speaker-ordered file would give a handful of speakers.
        _by = {}
        for c in clips:
            _by.setdefault(c.get("spk"), []).append(c)
        _order = sorted(_by, key=lambda k: str(k)); _sel, _i = [], 0
        while len(_sel) < n:
            _added = False
            for k in _order:
                if _i < len(_by[k]):
                    _sel.append(_by[k][_i]); _added = True
                    if len(_sel) >= n: break
            if not _added: break
            _i += 1
        clips = _sel
    elif n:
        clips = clips[:n]
    print(f"[serve] {source}: {len(clips)} of {n_available} clips | block {bl}", flush=True)

    eng = Engine.from_pretrained(
        model_dir,
        engine_config=PytorchEngineConfig(
            dtype="bfloat16", dllm_block_length=bl,
            dllm_unmasking_strategy=strategy,
            dllm_denoising_steps=steps, dllm_confidence_threshold=thr),
        trust_remote_code=True)
    print("[serve] engine built", flush=True)

    async def infer_one(inst, sid, feats):
        emb = prefix_embeds(feats)
        n_pre = emb.shape[0]
        gen = GenerationConfig(max_new_tokens=max_new, do_sample=False,
                               top_k=1, temperature=1.0)
        # top_k=1 forces greedy. do_sample=False alone does NOT: LMDeploy's
        # config conversion leaves top_k=50 / temperature=0.8, i.e. stochastic
        # sampling. temperature=1.0 is ALSO required: LMDeploy applies temperature
        # to the logits IN PLACE (logits_process._process_temperature_ does
        # scores.div_(temperature)) and hands that same tensor to the dLLM
        # unmasking strategy, so at temperature 0.8 a nominal 0.99 commit
        # threshold really fires at a true probability of ~0.975.
        # Measured cost on test-clean b4s4: 4.828 sampling vs 4.688
        # greedy (0.140 WER), against a 4.579 PyTorch reference.
        sp = SamplingParam.from_gen_config(gen_config=gen)
        inst.req_sender.send_async(RequestType.ADD_SESSION, dict(session_id=sid, response=False))
        msg = dict(token_ids=[PLACEHOLDER] * n_pre, session_id=sid, sampling_param=sp,
                   adapter_name=None,
                   input_embeddings=[InputEmbeddings(emb, 0, n_pre)],
                   input_multimodals=None, migration_request=gen.migration_request,
                   with_cache=gen.with_cache, preserve_cache=gen.preserve_cache)
        resp = inst.req_sender.send_async(RequestType.ADD_MESSAGE, msg)
        out = []
        while True:
            resp = await inst.req_sender.async_recv(resp, wait_main=True)
            if resp.type == ResponseType.SUCCESS:
                out = list(resp.data["token_ids"])
            elif resp.type in (ResponseType.FINISH, ResponseType.CANCEL):
                if resp.data and resp.data.get("token_ids") is not None:
                    out = list(resp.data["token_ids"])
                break
            else:
                print(f"[serve] unexpected resp {resp.type}", flush=True); break
        await inst.async_end(sid)
        return out

    # RESUMABILITY, ported from full_decode.py after two engine decodes died non-resumable
    # (test-other at 59%, the first final-decode attempt at 55%). Every clip appends to a
    # tagged .jsonl and is committed periodically, so any death costs at most ~25 clips.
    # The B6/B9 guards come with it: a config file pins the decoder's own settings, and a
    # resume validates CONFIG and CONTENT, never a bare line count.
    _cand = os.path.basename(model_dir.rstrip("/")).replace("engine_merged_", "")
    _tag = tag or f"engine_{source}_b{bl}_{_cand}"
    JL = f"/data/{_tag}_pairs.jsonl"
    CFG = f"/data/{_tag}_config.json"
    cfg_now = {"adapter_ckpt": adapter_ckpt, "model_dir": model_dir, "source": source,
               "block": bl, "steps": steps, "thr": thr, "strategy": strategy,
               "stride": stride, "n": n, "stratified": bool(stratified),
               "max_new": max_new, "n_clips": len(clips)}
    pairs, tot_tok, audio_s, done = [], 0, 0.0, 0
    if os.path.exists(JL):
        assert os.path.exists(CFG), (
            f"{JL} exists but {CFG} does not -- provenance unknown. Delete {JL} or fresh tag.")
        cfg_old = json.load(open(CFG))
        _diff = {k: (cfg_old.get(k), v) for k, v in cfg_now.items() if cfg_old.get(k) != v}
        assert not _diff, (f"tag '{_tag}' has partial output from a DIFFERENT config: {_diff}. "
                           f"Resuming would mix decoders in one WER. Fresh tag.")
        for line in open(JL):
            line = line.strip()
            if line:
                r = json.loads(line)
                pairs.append((r["ref"], r["hyp"])); tot_tok += int(r.get("ntok", 0))
        done = len(pairs)
        assert done <= len(clips), f"{JL} holds {done} > {len(clips)} clips -- corrupt; delete."
        for _i in range(done):
            assert pairs[_i][0] == clips[_i]["text"], (
                f"resume misalignment at {_i}: {pairs[_i][0][:40]!r} != "
                f"{clips[_i]['text'][:40]!r}. Delete {JL} and rerun.")
        audio_s = sum(c["features"].shape[0] / 12.5 for c in clips[:done])
        print(f"[serve] RESUME from clip {done} ({len(clips) - done} to go)", flush=True)
    else:
        with open(CFG, "w") as f:
            json.dump(cfg_now, f, indent=2)
        vol.commit()
    t_start = time.time()

    async def run():
        nonlocal tot_tok, audio_s
        inst = eng.create_instance()
        for i, it in enumerate(clips):
            if i < done:
                continue
            ids = await infer_one(inst, i + 1, it["features"])
            cut = ids
            for j, t in enumerate(ids):
                if t in EOS_IDS:
                    cut = ids[:j]; break
            hyp = tok.decode([t for t in cut if t not in EOS_IDS],
                             skip_special_tokens=True).strip()
            pairs.append((it["text"], hyp))
            tot_tok += len(cut)
            audio_s += it["features"].shape[0] / 12.5     # 12.5 Hz encoder frames -> seconds
            with open(JL, "a") as f:
                f.write(json.dumps({"ref": it["text"], "hyp": hyp, "ntok": len(cut)}) + "\n")
            if (i + 1) % 25 == 0:
                vol.commit()
            if (i + 1) % 250 == 0:
                print(f"[serve] {i+1}/{len(clips)}", flush=True)

    asyncio.run(run())
    wall = time.time() - t_start
    # Timing is only meaningful on a FRESH run: a resumed wall clock covers the tail alone.
    _timing_valid = (done == 0)

    # COMPLETENESS, asserted before any number is written.
    assert len(pairs) == len(clips), f"decoded {len(pairs)} of {len(clips)}"
    # review aff035e finding 4: len(pairs)==len(clips) does NOT prove the full set was
    # evaluated — a truncated or wrong feats file passes it. Pin the expected count.
    assert not expect_n or n_available == expect_n, (
        f"expected {expect_n} clips in {source}, feats file has {n_available}")

    from whisper_normalizer.english import EnglishTextNormalizer
    import jiwer
    nrm = EnglishTextNormalizer()
    refs = [nrm(r) for r, _ in pairs]
    hyps = [nrm(h) for _, h in pairs]
    # Filter on the REFERENCE, never the hypothesis: an empty hyp against a real ref must be
    # charged as full deletions, not dropped. Same polarity as the reference decode loop.
    keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    norm_corpus = round(jiwer.wer([r for r, _ in keep], [h for _, h in keep]) * 100, 2)

    # CASE-FOLDED macro WER, matching full_decode.py::_wer so the two are directly comparable.
    # The un-folded variant reads near 100% against lowercased references and is not a WER.
    def _wer(ref, hyp):
        r, h = ref.upper().split(), hyp.upper().split()
        d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
        for i in range(len(r) + 1):
            d[i][0] = i
        for j in range(len(h) + 1):
            d[0][j] = j
        for i in range(1, len(r) + 1):
            for j in range(1, len(h) + 1):
                d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1,
                              d[i-1][j-1] + (r[i-1] != h[j-1]))
        return d[len(r)][len(h)] / max(1, len(r))
    raw_macro = round(100 * sum(_wer(r, h) for r, h in pairs) / len(pairs), 2)

    # Pathology counters, mirroring the reference loop's gate. Read these BEFORE the WER.
    def _maxrep(s):
        w = s.split()
        best = run = 1
        for i in range(1, len(w)):
            run = run + 1 if w[i] == w[i-1] else 1
            best = max(best, run)
        return best
    n_empty = sum(1 for _, h in pairs if not h.strip())
    n_maxrep = sum(1 for _, h in pairs if _maxrep(h) >= 4)
    n_lenratio = sum(1 for r, h in pairs
                     if r.split() and len(h.split()) / max(len(r.split()), 1) > 1.5)
    n_severe = sum(1 for r, h in pairs
                   if (not h.strip()) or _maxrep(h) >= 4
                   or (r.split() and len(h.split()) / max(len(r.split()), 1) > 1.5))

    res = {"engine": "lmdeploy-0.14 pytorch dllm", "block_length": bl, "source": source,
           "denoising_steps": steps, "confidence_threshold": thr,
           "unmasking_strategy": strategy,
           "n_decoded": len(pairs), "n_available": n_available,
           "norm_corpus_wer": norm_corpus, "raw_macro_wer_casefolded": raw_macro,
           "pathology": {"n_empty": n_empty, "n_maxrep_ge4": n_maxrep,
                         "n_len_ratio_gt_1p5": n_lenratio, "n_severe": n_severe},
           "adapter_ckpt": adapter_ckpt, "adapter_stride": stride, "model_dir": model_dir,
           "wall_s": round(wall, 1), "audio_s": round(audio_s, 1),
           "resumed_at": done,
           "rtf": round(wall / max(audio_s, 1e-9), 5) if _timing_valid else None,
           "x_realtime": round(audio_s / max(wall, 1e-9), 1) if _timing_valid else None,
           "tok_per_s_singlestream": round(tot_tok / max(wall, 1e-9), 1) if _timing_valid else None,
           "clips_per_s": round(len(pairs) / max(wall, 1e-9), 2) if _timing_valid else None}
    # _tag was derived before decoding (it keys the resume files). Result lands beside them.
    with open(f"/data/{_tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(f"/data/{_tag}_pairs.jsonl", "w") as f:
        for r, h in pairs:
            f.write(json.dumps({"ref": r, "hyp": h}) + "\n")
    vol.commit()
    print("RESULT " + json.dumps(res), flush=True)
    return res


# ---------------------------------------------------------------------------------------------
@app.local_entrypoint()
def run_all(adapter: str = "", lora: str = "", stride: int = 1, n: int = 0,
            blocks: str = "2,4", source: str = "testclean", skip_merge: bool = False,
            merged_dir: str = "", tag_prefix: str = ""):
    """Merge once, then serve at each requested block length.

    Refuses to guess the checkpoints: serving the wrong adapter or the wrong LoRA produces a
    plausible, unflagged number, which is the failure this whole pipeline is built to avoid.

    Usage:
      modal run --detach modal_apps/engine_serve.py::run_all \
          --adapter /data/ctc_p2_sft30h_conv_ep21.pt \
          --lora /data/p3_lora30h_conv_cand10.pt --blocks 2,4
    """
    if not adapter.strip() or not lora.strip():
        print("REFUSING to guess. Pass --adapter and --lora explicitly.")
        print("  --adapter : the SFT adapter this chain trained against")
        print("  --lora    : the LoRA candidate to serve")
        return
    # Derive a distinct merged directory per candidate unless one is given, so two candidates
    # cannot land on the same path.
    _md = merged_dir or f"/data/engine_merged_{os.path.basename(lora).replace('.pt', '')}"
    print(f"[run_all] merged model dir: {_md}")
    if not skip_merge:
        m = merge.remote(lora_ckpt=lora, out_dir=_md)
        print(f"[merge] {m}")
    for b in [int(x) for x in blocks.split(",") if x.strip()]:
        _tag = f"{tag_prefix}engine_{source}_b{b}" if tag_prefix else ""
        r = serve.remote(adapter_ckpt=adapter, bl=b, stride=stride, source=source, n=n,
                         model_dir=_md, tag=_tag)
        print(f"[serve b{b}] {r}")


# ---------------------------------------------------------------------------------------------
# DECODE SWEEP. All engine dials, pruned to the non-degenerate grid; each arm writes its own
# tagged result + pairs, so a crash or relaunch skips finished arms. Speed metric per arm is the
# engine's own RTF, measured on the same GPU with nothing else running.
LCD = "low_confidence_dynamic"
SWEEP_GRID = ([(1, 1, 0.95, LCD)]                                        # b1: steps/thr irrelevant
              + [(2, st, th, LCD) for st in (1, 2) for th in (0.90, 0.95, 0.99)]
              + [(4, st, th, LCD) for st in (1, 2, 4) for th in (0.90, 0.95, 0.99)]
              + [(8, st, th, LCD) for st in (1, 4, 8) for th in (0.95, 0.99)]
              # the two never-tried unmasking strategies, at the main operating points
              + [(2, 2, 0.95, "sequential"), (2, 2, 0.95, "low_confidence_static"),
                 (4, 4, 0.95, "sequential"), (4, 4, 0.95, "low_confidence_static")]
              # the paper's full width range (SDAR sweeps 4-64), so the tail is measured
              # rather than inferred. sequential is the one wide-width unknown: committing
              # in order approximates AR, so it may degrade far more gracefully.
              + [(w, st, th, LCD) for w in (16, 32, 64) for st in (1, 4, 8)
                 for th in (0.95, 0.99)]
              + [(w, 4, 0.95, "sequential") for w in (16, 32, 64)]
              + [(w, 4, 0.95, "low_confidence_static") for w in (16, 32, 64)])


@app.function(image=img_serve, gpu=_GPU, timeout=6 * 3600, volumes={"/data": vol}, memory=32768)
def sweep_arms(adapter_ckpt: str, model_dir: str, source: str = "devclean", n: int = 300):
    import json, torch, gc
    done, failed = [], []
    for bl, st, th, strat in SWEEP_GRID:
        suffix = "" if strat == LCD else f"_{strat.split('_')[-1] if 'confidence' in strat else strat}"
        tag = f"sweep_{source}{n}_b{bl}s{st}t{int(round(th * 100))}{suffix}"
        vol.reload()
        if os.path.exists(f"/data/{tag}_result.json"):
            print(f"[sweep] {tag} already done -- skip", flush=True)
            done.append(tag); continue
        print(f"[sweep] ARM bl={bl} steps={st} thr={th} strat={strat}", flush=True)
        try:
            serve.local(adapter_ckpt=adapter_ckpt, bl=bl, stride=1, source=source, n=n,
                        model_dir=model_dir, tag=tag, steps=st, thr=th, stratified=True,
                        strategy=strat)
            done.append(tag)
        except Exception as e:
            # b1 may be rejected by the engine; record and continue rather than dying mid-grid.
            print(f"[sweep] ARM FAILED {tag}: {type(e).__name__}: {e}", flush=True)
            failed.append({"tag": tag, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        gc.collect(); torch.cuda.empty_cache()
    with open(f"/data/sweep_{source}{n}_summary.json", "w") as f:
        json.dump({"done": done, "failed": failed, "grid_size": len(SWEEP_GRID)}, f, indent=2)
    vol.commit()
    return {"done": len(done), "failed": len(failed)}


@app.local_entrypoint()
def sweep(adapter: str = "", merged_dir: str = "", source: str = "devclean", n: int = 300):
    assert adapter and merged_dir, "pass --adapter and --merged-dir explicitly; no guessing"
    print(sweep_arms.remote(adapter, merged_dir, source, n))


@app.function(image=img_serve, timeout=600)
def probe_dllm_opts():
    """What dLLM dials does this lmdeploy actually expose, and what values do they accept?"""
    import inspect
    from lmdeploy import PytorchEngineConfig
    import lmdeploy.pytorch.config as pc
    fields = {k: v for k, v in inspect.get_annotations(PytorchEngineConfig).items() if "dllm" in k}
    out = {"fields": {k: str(v) for k, v in fields.items()}}
    src = inspect.getsource(pc)
    import re
    m = re.findall(r"dllm_unmasking_strategy[^\n]*", src)
    out["strategy_lines"] = m[:6]
    from lmdeploy.pytorch.config import UnmaskingStrategy
    out["strategies"] = {e.name: e.value for e in UnmaskingStrategy}
    out["from_str"] = inspect.getsource(UnmaskingStrategy.from_str)
    return out


@app.local_entrypoint()
def probe_opts():
    import json
    print(json.dumps(probe_dllm_opts.remote(), indent=2))


# Phase B: frontier arms on FULL dev-clean. 300-clip rankings reverse (measured); the pick
# happens here, never on the screen. Same runner, n=0 = all 2703 clips.
PHASE_B = [(1, 1, 0.95, LCD), (4, 4, 0.95, "sequential"), (2, 2, 0.95, "sequential"),
           (2, 1, 0.99, LCD), (4, 2, 0.99, LCD)]


@app.function(image=img_serve, gpu=_GPU, timeout=8 * 3600, volumes={"/data": vol}, memory=32768)
def phaseb_arms(adapter_ckpt: str, model_dir: str):
    import json, torch, gc
    done, failed = [], []
    for bl, st, th, strat in PHASE_B:
        suffix = "" if strat == LCD else f"_{strat.split('_')[-1] if 'confidence' in strat else strat}"
        tag = f"phaseb_devclean_b{bl}s{st}t{int(round(th * 100))}{suffix}"
        vol.reload()
        if os.path.exists(f"/data/{tag}_result.json"):
            print(f"[phaseb] {tag} done -- skip", flush=True); done.append(tag); continue
        print(f"[phaseb] ARM bl={bl} steps={st} thr={th} strat={strat}", flush=True)
        try:
            serve.local(adapter_ckpt=adapter_ckpt, bl=bl, stride=1, source="devclean", n=0,
                        model_dir=model_dir, tag=tag, steps=st, thr=th, strategy=strat)
            done.append(tag)
        except Exception as e:
            print(f"[phaseb] FAILED {tag}: {e}", flush=True)
            failed.append(tag)
        gc.collect(); torch.cuda.empty_cache()
    return {"done": done, "failed": failed}


@app.local_entrypoint()
def phaseb(adapter: str = "", merged_dir: str = ""):
    assert adapter and merged_dir
    print(phaseb_arms.remote(adapter, merged_dir))


@app.local_entrypoint()
def l3_width_sweep(cand: str = "8", merged_dir: str = "/data/engine_merged_l3b32_cand8",
                   widths: str = "4,8,16,32,64"):
    """Does the boundary rule hold in reverse on the block-32-trained model?

    The block-4 model's width sweep proved decode width is bounded by training width: pushed
    past block 4 it breaks (112/114 broken at block 8, empty outputs). L3's own dial sweep only
    ever decoded the block-32 RETRAIN at its native width -- we never checked whether a model
    trained WIDE still works at NARROWER widths. That's an untested assumption, not a measured
    fact, and this entrypoint measures it directly, full dev-clean, no subset shortcuts.

    Steps scaled 1:1 with width (matches the champion's block4/steps4 convention); dynamic
    strategy, since that is what won on this model in the earlier dial sweep. Fresh tags, so
    timing records properly (nothing here is a resume).
    """
    for w in [int(x) for x in widths.split(",") if x.strip()]:
        tag = f"l3wsweep_b32_w{w}_c{cand}"
        fc = serve.spawn(adapter_ckpt="/data/ctc_p2_sft30h_conv_ep21.pt", bl=w, stride=1,
                         source="devclean", n=0, model_dir=merged_dir, tag=tag,
                         steps=w, thr=0.95, strategy="low_confidence_dynamic")
        print(f"spawned {tag} (width {w}) -> {fc.object_id}")
    print("Results land as /data/l3wsweep_b32_w{W}_c{cand}_result.json, full dev-clean each.")


@app.local_entrypoint()
def l3_screen(adapter: str = "/data/ctc_p2_sft30h_conv_ep21.pt", cands: str = "8,16,20,25",
              bl: int = 32, steps: int = 8, thr: float = 0.95,
              strategy: str = "low_confidence_dynamic"):
    """L3 candidate screen: spawn one FULL dev-clean decode per merged b32 candidate.

    Fire-and-forget (spawn, not remote): the laptop exits in seconds and the arms run
    server-side in parallel — the stable-host rule. Each arm writes its own tagged result +
    pairs and is append-resumable, so a relaunch skips finished work.
    """
    for e in [c.strip() for c in cands.split(",") if c.strip()]:
        md = f"/data/engine_merged_l3b32_cand{e}"
        fc = serve.spawn(adapter_ckpt=adapter, bl=bl, stride=1, source="devclean", n=0,
                         model_dir=md, tag=f"l3screen_cand{e}", steps=steps, thr=thr,
                         strategy=strategy)
        print(f"spawned l3screen_cand{e} -> {fc.object_id}")
    print("Arms run server-side; results land as /data/l3screen_cand{N}_result.json")


@app.local_entrypoint()
def l3_dials(cand: str = "8", adapter: str = "/data/ctc_p2_sft30h_conv_ep21.pt"):
    """L3 fairness sweep: the block-32 winner's decode dials, plus a same-GPU b4 control.

    WHY THIS EXISTS. The b32 screen (§L3) ran every arm with confidence-ordered commits, while
    the SHIPPED b4 number 4.78 is itself the product of a 50-arm sweep in which `sequential`
    commits measured 0.22 BETTER. Comparing an unswept challenger against a swept incumbent
    tests how much sweeping is worth, not how good the base model is. These arms make the two
    sides comparable.

    IT ALSO SUPPLIES THE MISSING SPEED NUMBER. Every screen arm was resumed after a launch
    incident, and serve() nulls timing on resumed runs by design, so no throughput was recorded.
    Fresh tags here mean `done == 0`, so timing is valid.

    THE CONTROL ARM IS NOT OPTIONAL. The shipped 7.0x was measured on an A100; these run on an
    A10G, so a cross-GPU speed ratio would be meaningless. The b4 champion decodes in the SAME
    session on the SAME hardware, which makes the ratio real.

    PRE-REGISTERED (before any number exists): if the best arm here still misses the ship gate
    -- dominate, or >=2x speed at <=+0.5 WER vs 4.78 -- L3 closes as a negative result and the
    b4 configuration stays shipped. No further attempts.
    """
    md32 = f"/data/engine_merged_l3b32_cand{cand}"
    ARMS = [
        # (model_dir, bl, steps, thr, strategy, tag)
        (md32, 32, 8,  0.95, LCD,          f"l3d_b32s8t95_dyn_c{cand}"),    # repeat + timing
        (md32, 32, 8,  0.95, "sequential", f"l3d_b32s8t95_seq_c{cand}"),    # the fairness fix
        (md32, 32, 16, 0.95, "sequential", f"l3d_b32s16t95_seq_c{cand}"),   # more steps
        (md32, 32, 16, 0.95, LCD,          f"l3d_b32s16t95_dyn_c{cand}"),   # steps vs strategy
        (md32, 32, 8,  0.99, "sequential", f"l3d_b32s8t99_seq_c{cand}"),    # threshold
        ("/data/engine_merged_champ_cand20", 4, 4, 0.95, "sequential",
         "l3d_b4s4t95_seq_CONTROL"),                                        # same-GPU reference
    ]
    for model_dir, bl, steps, thr, strat, tag in ARMS:
        fc = serve.spawn(adapter_ckpt=adapter, bl=bl, stride=1, source="devclean", n=0,
                         model_dir=model_dir, tag=tag, steps=steps, thr=thr, strategy=strat)
        print(f"spawned {tag} -> {fc.object_id}")
    print("Results land as /data/<tag>_result.json with a VALID x_realtime (fresh tags).")


@app.local_entrypoint()
def one_arm(adapter: str = "", merged_dir: str = "", bl: int = 8, steps: int = 8,
            thr: float = 0.99, strategy: str = "low_confidence_dynamic",
            source: str = "devclean", n: int = 0, tag: str = ""):
    """Single fully-dialled arm. Used to append arms to Phase B on request."""
    assert adapter and merged_dir
    _tag = tag or f"phaseb_{source}_b{bl}s{steps}t{int(round(thr*100))}"
    print(serve.remote(adapter_ckpt=adapter, bl=bl, stride=1, source=source, n=n,
                       model_dir=merged_dir, tag=_tag, steps=steps, thr=thr,
                       strategy=strategy))


# ---------------------------------------------------------------------------------------------
# CAN THE CHAMPION RUN WITHOUT A GPU? Measured, not argued. NO gpu= on this function, so it runs
# on CPU only. It decodes REAL cached dev clips with the champion adapter + LoRA through the
# reference loop, so the answer includes both "does it work" and "how slow".
@app.function(image=img_merge, timeout=3600, volumes={"/data": vol}, memory=65536, cpu=8.0)
def cpu_decode_probe(adapter_ckpt: str = "/data/ctc_p2_sft30h_conv_ep21.pt",
                     lora_ckpt: str = "/data/p3_lora30h_conv_cand20.pt",
                     n: int = 3, bl: int = 2, steps: int = 4, thr: float = 0.95,
                     dtype: str = "float32"):
    """Champion, CPU only, reference-loop decode of `n` real clips. Reports seconds per clip
    and seconds per second of audio, so the result is comparable to the 7.0x GPU figure."""
    import torch, json, time
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    torch.set_num_threads(8)
    DT = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    MASK, EOS = 151669, (151643, 151645)
    t_load = time.time()
    model, tok = load_patched_sdar(device="cpu", dtype=DT,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    set_peft_model_state_dict(model, torch.load(lora_ckpt, weights_only=False,
                                                map_location="cpu")["lora"])
    model.eval()
    embed = model.get_input_embeddings()
    st = torch.load(adapter_ckpt, weights_only=False, map_location="cpu")
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=st.get("adapter_stride", 1), adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    load_s = time.time() - t_load
    print(f"[cpu] loaded in {load_s:.0f}s, dtype={dtype}", flush=True)

    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)[:n]
    nl_id = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK]]))

    def sm(L):
        blk = torch.arange(L) // bl
        return (blk[None, :] <= blk[:, None])[None, None]

    rows, tot_s, tot_audio, tot_fwd = [], 0.0, 0.0, 0
    for it in clips:
        t0 = time.time(); nfwd = 0
        with torch.no_grad():
            h = adapter(it["features"].float()).to(DT)
            pad = (-h.shape[0]) % bl
            if pad:
                h = torch.cat([h, embed(torch.tensor([nl_id])).to(h.dtype).repeat(pad, 1)], dim=0)
            committed, out = h.unsqueeze(0), []
            for _ in range(160 // bl):
                block_e = mask_e.repeat(1, bl, 1).clone(); btok = [None] * bl
                for _s in range(steps):
                    cur = torch.cat([committed, block_e], dim=1)
                    lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits; nfwd += 1
                    P = committed.shape[1]
                    conf, tk = lg[0, P:P + bl].float().softmax(-1).max(-1)
                    any_c = False
                    for i in range(bl):
                        if btok[i] is None and conf[i].item() > thr:
                            btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]; any_c = True
                    if not any_c:
                        for i in conf.argsort(descending=True).tolist():
                            if btok[i] is None:
                                btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]; break
                    if all(t is not None for t in btok):
                        break
                cur = torch.cat([committed, block_e], dim=1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits; nfwd += 1
                P = committed.shape[1]
                for i in range(bl):
                    if btok[i] is None:
                        t_ = int(lg[0, P + i].argmax()); btok[i] = t_
                        block_e[0, i] = embed(torch.tensor([t_]))[0]
                committed = torch.cat([committed, block_e], dim=1)
                if any(t_ in EOS for t_ in btok):
                    out.extend(btok[:min(i for i, t_ in enumerate(btok) if t_ in EOS)]); break
                out.extend(btok)
        dt = time.time() - t0
        audio_s = it["features"].shape[0] / 12.5      # encoder emits 12.5 frames per second
        hyp = tok.decode([t_ for t_ in out if t_ not in EOS], skip_special_tokens=True).strip()
        tot_s += dt; tot_audio += audio_s; tot_fwd += nfwd
        rows.append({"audio_s": round(audio_s, 2), "wall_s": round(dt, 1),
                     "forwards": nfwd, "ref": it["text"][:70], "hyp": hyp[:70]})
        print(f"[cpu] {audio_s:5.1f}s audio -> {dt:6.1f}s wall ({nfwd} forwards)  {hyp[:60]}",
              flush=True)
    res = {"device": "cpu", "dtype": dtype, "threads": 8, "n_clips": len(rows),
           "load_s": round(load_s, 1), "total_wall_s": round(tot_s, 1),
           "total_audio_s": round(tot_audio, 1),
           "x_realtime": round(tot_audio / max(tot_s, 1e-9), 3),
           "slowdown_vs_gpu_7x": round(7.0 / max(tot_audio / max(tot_s, 1e-9), 1e-9), 1),
           "mean_s_per_forward": round(tot_s / max(tot_fwd, 1), 3), "clips": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "clips"}, indent=2), flush=True)
    with open(f"/data/cpu_decode_probe_{dtype}.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def cpu_probe(n: int = 3, dtype: str = "float32"):
    """Answer 'can the champion run without a GPU' with a measurement."""
    fc = cpu_decode_probe.spawn(n=n, dtype=dtype)
    print(f"spawned cpu_decode_probe ({dtype}) -> {fc.object_id}")
