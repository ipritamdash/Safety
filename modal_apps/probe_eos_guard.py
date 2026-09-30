"""probe_eos_guard.py — measure the EOS guard instead of estimating it.

WHAT THE GUARD IS. Suppress the EOS tokens while decoding the FIRST block, so the model cannot
terminate before emitting anything. This is not a bespoke trick: HuggingFace's GenerationConfig
exposes `begin_suppress_tokens` with a dedicated `SuppressBeginTokens` logit processor ("tokens
that will be suppressed at the beginning of the generation ... log probs set to -inf"), and
Whisper ships with it configured. `min_new_tokens` / `min_length` are the same family.

WHY IT IS SAFE TO SCOPE THIS TO ONE CLIP. probe_eos_prior.py measured the first-token EOS
probability for ALL 2620 test-clean clips under this exact model and prefix construction:
    cand14   : 1 clip > 0.95 (clip 1261 at 0.966), 0 clips in 0.10-0.95, 2619 clips <= 0.10
    champion : 0 clips > 0.95, max over the whole set 3.1e-05
So the guard can only alter a decode where EOS would otherwise win in block 0, and there is
exactly one such clip. That makes the exact new corpus WER computable by re-decoding ONE clip and
substituting its edit count -- no full re-decode needed, and the result is exact rather than
extrapolated.

WHAT I DO NOT KNOW GOING IN, and this is the point of measuring. Preventing the empty output does
NOT guarantee an improvement. Forcing a non-EOS token could produce a loop or garbage costing
MORE than the 43 deletions an empty hypothesis costs. Two variants are therefore tested:
    A. suppress EOS in block 0 only
    B. suppress EOS until at least MIN_CONTENT tokens have been emitted
CONTROLS: three clips that decode normally are run with and without the guard; their outputs must
be BYTE-IDENTICAL, which is the check that the guard is inert everywhere it should be.

Run:  modal run --detach modal_apps/probe_eos_guard.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "peft", "whisper_normalizer", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-eosguard")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

TOKEN_BUDGET = 160
BL = 2
TARGET = 1261
CONTROLS = [1260, 1262, 100]
MIN_CONTENT = 4


@app.function(image=img, gpu="A10G", timeout=3600, volumes={"/data": vol}, retries=2)
def run(lora: str = "/data/lora30h_blank_cand14.pt",
        adapter_ckpt: str = "/data/ctc_sft30h_blank_stair_best.pt"):
    import json, torch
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
    st_l = torch.load(lora, weights_only=False, map_location=dev)
    set_peft_model_state_dict(model, st_l["lora"]); model.eval()
    embed = model.get_input_embeddings()
    ad = torch.load(adapter_ckpt, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      stride=ad.get("adapter_stride", 2),
                      adapter_kind=ad.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()
    clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    nl = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK_ID]], device=dev))
    norm = EnglishTextNormalizer()
    EOS_T = torch.tensor(list(EOS_IDS), device=dev)

    def sm(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    @torch.no_grad()
    def dec(feats, guard=None):
        """VERBATIM full_decode.py::dec, with ONE addition: when `guard` fires, EOS logits are
        set to -inf before the softmax, which is exactly what SuppressBeginTokens does."""
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            h = torch.cat([h, embed(torch.tensor([nl], device=dev)).to(h.dtype).repeat(pad, 1)], 0)
        comm = h.unsqueeze(0); out = []
        for blk in range(TOKEN_BUDGET // BL):
            be = mask_e.repeat(1, BL, 1).clone(); bt = [None]*BL
            suppress = (guard == "block0" and blk == 0) or \
                       (guard == "mincontent" and len(out) < MIN_CONTENT)
            for _s in range(4):
                cur = torch.cat([comm, be], 1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits
                P = comm.shape[1]
                sl = lg[0, P:P+BL]
                if suppress:
                    sl = sl.clone()
                    sl[:, EOS_T] = float("-inf")
                cf, tk = sl.softmax(-1).max(-1)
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
                sl2 = lg[0]
                for i in range(BL):
                    if bt[i] is None:
                        row = sl2[P+i].clone()
                        if suppress:
                            row[EOS_T] = float("-inf")
                        t = int(row.argmax()); bt[i] = t
                        be[0, i] = embed(torch.tensor([t], device=dev))[0]
            comm = torch.cat([comm, be], 1)
            if any(t in EOS_IDS for t in bt):
                c = min(i for i, t in enumerate(bt) if t in EOS_IDS)
                out.extend(bt[:c+1]); break
            out.extend(bt)
        return tok.decode([t for t in out if t not in EOS_IDS], skip_special_tokens=True).strip()

    def ed(r, h):
        r, h = r.split(), h.split()
        d = list(range(len(h)+1))
        for i in range(1, len(r)+1):
            p = d[:]; d[0] = i
            for j in range(1, len(h)+1):
                d[j] = min(p[j]+1, d[j-1]+1, p[j-1]+(r[i-1] != h[j-1]))
        return d[len(h)]

    res = {"target": TARGET, "min_content": MIN_CONTENT, "variants": {}, "controls": {}}
    ref = norm(clips[TARGET]["text"])
    res["ref"] = ref; res["ref_words"] = len(ref.split())
    for name in (None, "block0", "mincontent"):
        hyp = dec(clips[TARGET]["features"], guard=name)
        hn = norm(hyp)
        res["variants"][name or "baseline"] = {
            "hyp": hyp, "hyp_words": len(hn.split()), "edits": ed(ref, hn)}
        print(f"[guard] {name or 'baseline':11s} words {len(hn.split()):3d} edits "
              f"{ed(ref, hn):3d} | {hyp[:64]!r}", flush=True)

    # CONTROLS: the guard must be INERT on clips that already decode normally
    for ci in CONTROLS:
        a = dec(clips[ci]["features"], guard=None)
        b = dec(clips[ci]["features"], guard="block0")
        c = dec(clips[ci]["features"], guard="mincontent")
        res["controls"][str(ci)] = {"identical_block0": a == b, "identical_mincontent": a == c,
                                    "words": len(norm(a).split())}
        print(f"[guard] control {ci}: block0 identical={a==b}  mincontent identical={a==c}",
              flush=True)

    with open("/data/probe_eos_guard_result.json", "w") as fp:
        json.dump(res, fp, indent=2)
    vol.commit()
    print("EOSGUARD " + json.dumps({k: {"words": v["hyp_words"], "edits": v["edits"]}
                                    for k, v in res["variants"].items()}), flush=True)
    return res


@app.local_entrypoint()
def main():
    fc = run.spawn()
    print(f"spawned probe_eos_guard -> {fc.object_id}")
