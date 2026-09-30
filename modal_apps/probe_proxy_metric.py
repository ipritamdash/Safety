"""probe_proxy_metric.py — is there a cheap metric that ranks checkpoints like real decode does?

THE PROBLEM. Checkpoint selection currently uses dev-CE, a TEACHER-FORCED cross-entropy: the
positions before the scored block are filled with ground-truth tokens, so the model is never
asked to survive its own mistakes. Measured consequence on the three checkpoints whose real
dev-clean WER we know:

    ckpt     epoch   dev-CE    real dev-clean WER   severe clips
    cand14     14    0.5667          5.60                0
    cand8       8    0.5581          5.81                1
    cand9       9    0.5573          5.87                3

Spearman(dev-CE, real WER) = -1.00 -- exactly inverted. dev-CE picked epoch 10, which failed
significance; its patience rule then stopped training at epoch 14, which turned out to be the
best model. (n=3, so p ~ 0.17 on its own; it is the mechanism plus the ranking, not the ranking
alone, that condemns dev-CE.)

WHY NOT JUST DECODE EVERY EPOCH. A real block-2 decode of full dev-clean is ~64 min, $2.12. Over
25 epochs that is $53 -- more than the training run it is selecting from.

THE CANDIDATE. A ONE-STEP whole-canvas decode: lay out a fully-masked canvas after the audio
prefix, take ONE forward, and read the argmax at every position. Under the staircase mask each
block sees only masked blocks, so every token is predicted from audio alone. That is one forward
per clip instead of ~46. NOT 46x cheaper, though: attention is O(L^2) and the one-step forward
runs on a LONGER sequence (prefix ~50 + a 160-token canvas = ~210) than a typical decode step
(~63 tokens). Comparing summed L^2 gives roughly 4x cheaper, not 46x -- ~16 min vs ~64 min per
checkpoint on full dev-clean. The run measures it rather than trusting either figure. Unlike a CE it
produces TEXT -- so it can be scored with the same WER function and the same pathology detector,
and it can see looping, truncation and termination, which is precisely what dev-CE cannot.

WHAT THIS MEASURES, and the honest reading. The proxy's absolute WER will be much worse than a
real decode; that does not matter. The only question is whether it RANKS checkpoints the same
way. Pre-registered:
  * Spearman(proxy, real) = +1.0 across the three known checkpoints -> the proxy earns its place
    and a no-early-stop run becomes affordable to select from.
  * Spearman <= 0 -> it is no better than dev-CE; report that and fall back to decoding a subset.
  * In between (n=3 admits only +1, +0.5, -0.5, -1) -> not enough evidence either way; say so
    rather than adopt it.

Cost ~$1.75 all in (3 arms x ~16 min + one model load), at a measured $2/A100-hour. An earlier
draft of this docstring said $0.25 on the strength of the wrong 46x figure.

Worth it because a validated proxy turns per-epoch selection from $53 into roughly $2 for a
25-epoch run -- and because the alternative is continuing to select on a metric measured to rank
these checkpoints exactly backwards.

Run:  modal run --detach modal_apps/probe_proxy_metric.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "peft", "whisper_normalizer", "einops",
                 "jiwer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-proxymetric")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

ADAPTER = "/data/ctc_sft30h_blank_stair_best.pt"
# the three checkpoints whose REAL full-dev-clean WER is already measured
ARMS = [("cand14", "/data/lora30h_blank_cand14.pt", 5.60),
        ("cand8",  "/data/lora30h_blank_cand8.pt",  5.81),
        ("cand9",  "/data/lora30h_blank_cand9.pt",  5.87)]
BL = 2                 # match the decode convention the proxy is trying to predict
TOKEN_BUDGET = 160


@app.function(image=img, gpu="A100", timeout=3*3600, volumes={"/data": vol}, retries=2)
def run():
    import json, time, statistics, torch, jiwer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                  repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    embed = model.get_input_embeddings()
    ad = torch.load(ADAPTER, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=ad.get("adapter_stride", 2),
                      adapter_kind=ad.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()

    # stratified full dev-clean, same construction as full_decode.py's devclean source
    _all = torch.load("/data/dev_clean_feats.pt", weights_only=False, map_location="cpu")
    _by = {}
    for c in _all:
        _by.setdefault(c["spk"], []).append(c)
    _order = sorted(_by); clips = []; _i = 0
    while len(clips) < len(_all):
        added = False
        for sp in _order:
            if _i < len(_by[sp]):
                clips.append(_by[sp][_i]); added = True
        if not added:
            break
        _i += 1
    print(f"[proxy] {len(clips)} clips, {len({c['spk'] for c in clips})} speakers", flush=True)

    norm = EnglishTextNormalizer()
    nl = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK_ID]], device=dev))

    def sm(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    @torch.no_grad()
    def one_step(feats):
        """ONE forward. Prefix + a fully-masked canvas; read the argmax everywhere."""
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            h = torch.cat([h, embed(torch.tensor([nl], device=dev)).to(h.dtype).repeat(pad, 1)], 0)
        canvas = mask_e.repeat(1, TOKEN_BUDGET, 1)
        inp = torch.cat([h.unsqueeze(0), canvas], 1)
        lg = model(inputs_embeds=inp, attention_mask=sm(inp.shape[1])).logits
        ids = lg[0, h.shape[0]:].argmax(-1).tolist()
        cut = ids
        for j, t in enumerate(ids):
            if t in EOS_IDS:
                cut = ids[:j]; break
        return tok.decode([t for t in cut if t not in EOS_IDS], skip_special_tokens=True).strip()

    def maxrun(ws):
        b = c = 1
        for j in range(1, len(ws)):
            c = c+1 if ws[j] == ws[j-1] else 1
            b = max(b, c)
        return b if ws else 0

    def _sig():
        """A few lora_A values, to PROVE each arm really loaded different weights. Without this
        the three arms could silently be the same model and the Spearman would be meaningless."""
        out_ = {}
        for k_, v_ in model.named_parameters():
            if "lora_A" in k_:
                out_[k_] = v_.detach().float().flatten()[:8].clone()
                if len(out_) >= 4:
                    break
        return out_

    out = {"n_clips": len(clips), "block": BL, "arms": {}}
    _seen = {}
    for tag, lora_p, real_wer in ARMS:
        st = torch.load(lora_p, weights_only=False, map_location=dev)
        inc = set_peft_model_state_dict(model, st["lora"])
        assert not getattr(inc, "unexpected_keys", None), "LoRA config mismatch"
        sig = _sig()
        assert sig, "no lora_A parameters found -- LoraConfig did not wrap the model"
        for prev, psig in _seen.items():
            same = all(torch.allclose(sig[k], psig[k]) for k in sig if k in psig)
            assert not same, f"arm '{tag}' has weights identical to '{prev}' -- swap did not apply"
        _seen[tag] = sig
        model.eval()
        t0 = time.time(); pairs = []; n_empty = n_rep = 0
        for k, c in enumerate(clips):
            hyp = one_step(c["features"])
            pairs.append((c["text"], hyp))
            hw = norm(hyp).split()
            n_empty += (not hw)
            n_rep += (maxrun(hw) >= 4 and maxrun(hw) > maxrun(norm(c["text"]).split()))
            if (k+1) % 800 == 0:
                print(f"[proxy] {tag} {k+1}/{len(clips)}", flush=True)
        wall = time.time() - t0
        refs = [norm(r) for r, _ in pairs]; hyps = [norm(h) for _, h in pairs]
        keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
        proxy = jiwer.wer([r for r, _ in keep], [h for _, h in keep]) * 100
        out["arms"][tag] = {"proxy_wer": round(proxy, 3), "real_dev_clean_wer": real_wer,
                            "n_empty": n_empty, "n_repeat": n_rep,
                            "wall_seconds": round(wall, 1),
                            "clips_per_min": round(len(clips)/wall*60, 1)}
        print(f"[proxy] {tag}: proxy {proxy:.2f}  (real {real_wer})  "
              f"empty {n_empty} rep {n_rep}  {wall/60:.1f} min", flush=True)

    def spearman(a, b):
        ra = [sorted(a).index(x) for x in a]; rb = [sorted(b).index(x) for x in b]
        n = len(a); d = sum((x-y)**2 for x, y in zip(ra, rb))
        return 1 - 6*d/(n*(n*n-1))

    tags = [t for t, _, _ in ARMS]
    pv = [out["arms"][t]["proxy_wer"] for t in tags]
    rv = [out["arms"][t]["real_dev_clean_wer"] for t in tags]
    rho = spearman(pv, rv)
    out["spearman_proxy_vs_real"] = round(rho, 3)
    out["ranking_proxy"] = [t for _, t in sorted(zip(pv, tags))]
    out["ranking_real"] = [t for _, t in sorted(zip(rv, tags))]
    # With n=3 the only attainable Spearman values are -1.0, -0.5, +0.5, +1.0. So +1.0 is the
    # ONLY pass; +0.5 means it got one pair wrong and is not usable for selection. Three points
    # cannot establish a correlation -- what this can do is FALSIFY the proxy cheaply, which is
    # the point. A pass here justifies the larger validation, it does not complete it.
    out["spearman_attainable_at_n3"] = [-1.0, -0.5, 0.5, 1.0]
    out["verdict"] = ("proxy reproduces the real ranking on all 3 -- worth carrying forward, "
                      "though n=3 cannot establish correlation, only fail to refute it"
                      if rho == 1.0 else
                      "proxy does NOT reproduce the real ranking -- do not adopt it")
    print(f"\n[proxy] proxy ranking {out['ranking_proxy']}", flush=True)
    print(f"[proxy] real  ranking {out['ranking_real']}", flush=True)
    print(f"[proxy] Spearman = {rho:+.3f} -> {out['verdict']}", flush=True)
    with open("/data/probe_proxy_metric_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("PROXY_RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned probe_proxy_metric -> {fc.object_id}")
