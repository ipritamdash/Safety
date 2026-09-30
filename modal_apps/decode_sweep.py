"""decode_sweep.py — does the BLOCK STRUCTURE cause the multi-token-word failure?

WHY. Forensic analysis of the 6.05% champion's 2620 test-clean outputs:
  - words needing >1 SDAR token fail 12.1x more often (36.63% vs 3.03%)
  - it SURVIVES a frequency control (freq 5-19: 38.3% multi-token vs 3.7% single-token)
  - 608 errors (1.15 WER pts) are word FRAGMENTS: moonbeams->beams, comprehended->'compreh'
Hypothesis: inside a block, attention is bidirectional and a slot can be revised across
denoising steps; ACROSS a block boundary a committed token is final. A multi-token word that
straddles a boundary commits its first piece before the evidence for the continuation exists.

THE CONFOUND THIS BREAKS. block-2 beats block-4 (5.39 vs 6.16 norm). But with `steps` denoise
passes PER BLOCK, block-2 spends 4 passes on 2 slots while block-4 spends 4 on 4 slots --
block-2 simply buys 2x the compute per token. So the block-2 advantage may be COMPUTE, not
structure. `b4s8` gives block-4 the same compute per token as the block-2 baseline; if it then
matches or beats block-2, larger revisable blocks are viable and directly fix straddling.

NO TRAINING. Decode-only. The model, adapter and dev-300 features are loaded ONCE and every
config runs in the same container -- otherwise startup dominates the experiment's cost.

SANITY GATE: config `base` is bit-identical in settings to the run that scored 5.39 norm /
5.74 raw on dev-300. If it does not reproduce, the sweep is void and nothing else is read.

INSTRUMENTATION: for every emitted word we record whether its tokens straddle a block
boundary. That converts the hypothesis from plausible to measured -- offline we compare the
error rate of straddling vs non-straddling words.

Run:  modal run --detach modal_apps/decode_sweep.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-sweep")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

TOKEN_BUDGET = 160
BASELINE_NORM = 5.39      # dev-300, block-2, 4 steps, thresh 0.95 -- must reproduce
BASELINE_RAW  = 5.74

# (tag, block, steps, threshold, why)
CONFIGS = [
    ("base",   2, 4, 0.95, "reproduces the 5.39 baseline -- sanity gate"),
    ("b4s8",   4, 8, 0.95, "block-4 at EQUAL compute/token vs base: structure vs compute"),
    ("b2s8",   2, 8, 0.95, "is the baseline simply step-starved?"),
    ("b1",     1, 1, 0.95, "fully sequential ceiling: no cross-block commitment at all"),
    ("b2t90",  2, 4, 0.90, "commit earlier -- if premature commitment hurts, this is worse"),
    ("b2t99",  2, 4, 0.99, "commit later, more revision before locking a token in"),
]


def _wer(ref, hyp):
    r, h = ref.upper().split(), hyp.upper().split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    return d[len(r)][len(h)]/max(1, len(r))


@app.function(image=img, gpu="A10G", timeout=10*3600, volumes={"/data": vol}, retries=3)
def sweep(lora_ckpt: str = "/data/lora30h_lossfix_v3_best.pt",
          adapter_ckpt: str = "/data/ctc_sft30h_stair_best.pt"):
    import os, json, statistics, torch, jiwer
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
    st_l = torch.load(lora_ckpt, weights_only=False, map_location=dev)
    set_peft_model_state_dict(model, st_l["lora"]); model.eval()
    embed = model.get_input_embeddings(); H = model.config.hidden_size
    ad = torch.load(adapter_ckpt, weights_only=False, map_location=dev)
    adapter = Adapter(in_dim=1024, out_dim=H, stride=ad.get("adapter_stride", 2),
                      adapter_kind=ad.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(ad["adapter"]); adapter.eval()
    print(f"[sweep] LoRA ep {st_l.get('epoch')} | adapter ep {ad.get('epoch')}", flush=True)

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    clips = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                clips.append(it)
    clips = sorted(clips, key=lambda x: x["idx"])
    print(f"[sweep] dev-300: {len(clips)} clips", flush=True)

    nl = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([[MASK_ID]], device=dev))
    norm = EnglishTextNormalizer()

    @torch.no_grad()
    def dec(feats, BL, steps, thresh):
        """Returns (text, word_spans) where word_spans[i] = True if word i straddles a block."""
        h = adapter(feats.to(dev).float()).to(torch.bfloat16)
        pad = (-h.shape[0]) % BL
        if pad:
            h = torch.cat([h, embed(torch.tensor([nl], device=dev)).to(h.dtype).repeat(pad, 1)], 0)
        comm = h.unsqueeze(0); out, blk = [], []
        b = torch.arange(TOKEN_BUDGET + comm.shape[1] + BL, device=dev)

        def sm(L):
            bb = b[:L] // BL
            return (bb[None, :] <= bb[:, None])[None, None]

        for bi in range(TOKEN_BUDGET // BL):
            be = mask_e.repeat(1, BL, 1).clone(); bt = [None]*BL
            for _s in range(steps):
                cur = torch.cat([comm, be], 1)
                lg = model(inputs_embeds=cur, attention_mask=sm(cur.shape[1])).logits
                P = comm.shape[1]
                cf, tk = lg[0, P:P+BL].softmax(-1).max(-1)
                ac = False
                for i in range(BL):
                    if bt[i] is None and cf[i].item() > thresh:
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
                        t = int(lg[0, P+i].argmax()); bt[i] = t
                        be[0, i] = embed(torch.tensor([t], device=dev))[0]
            comm = torch.cat([comm, be], 1)
            if any(t in EOS_IDS for t in bt):
                c = min(i for i, t in enumerate(bt) if t in EOS_IDS)
                out.extend(bt[:c+1]); blk.extend([bi]*(c+1)); break
            out.extend(bt); blk.extend([bi]*BL)

        keep = [(t, k) for t, k in zip(out, blk) if t not in EOS_IDS]
        text = tok.decode([t for t, _ in keep], skip_special_tokens=True).strip()
        # group tokens into words; a word starts at a token whose piece begins a new word
        spans, cur_blocks = [], []
        pieces = tok.convert_ids_to_tokens([t for t, _ in keep])
        for (t, k), pc in zip(keep, pieces):
            starts = pc.startswith("Ġ") or pc.startswith("▁") or pc.startswith(" ")
            if starts and cur_blocks:
                spans.append(len(set(cur_blocks)) > 1); cur_blocks = []
            cur_blocks.append(k)
        if cur_blocks:
            spans.append(len(set(cur_blocks)) > 1)
        return text, spans

    results = {}
    for tag, BL, steps, thresh, why in CONFIGS:
        print(f"\n[sweep] === {tag}: block={BL} steps={steps} thresh={thresh} | {why} ===",
              flush=True)
        pairs, allspans = [], []
        for i, it in enumerate(clips):
            txt, spans = dec(it["features"], BL, steps, thresh)
            pairs.append((it["text"], txt)); allspans.append(spans)
            if (i+1) % 100 == 0:
                print(f"[sweep] {tag} {i+1}/{len(clips)}", flush=True)
        raw = round(100*statistics.mean(_wer(r, h) for r, h in pairs), 2)
        refs = [norm(r) for r, _ in pairs]; hyps = [norm(h) for _, h in pairs]
        keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
        corp = round(jiwer.wer([r for r, _ in keep], [h for _, h in keep])*100, 2)
        nspan = sum(sum(s) for s in allspans); nword = sum(len(s) for s in allspans)
        res = {"tag": tag, "block": BL, "steps": steps, "thresh": thresh, "why": why,
               "raw_macro_wer": raw, "norm_corpus_wer": corp,
               "words": nword, "straddling_words": nspan,
               "pct_straddling": round(100*nspan/max(1, nword), 2)}
        results[tag] = res
        print(f"[sweep] {tag}: raw {raw}  norm {corp}  straddling {res['pct_straddling']}%",
              flush=True)
        with open(f"/data/sweep_{tag}_pairs.jsonl", "w") as fp:
            for (r, h), s in zip(pairs, allspans):
                fp.write(json.dumps({"ref": r, "hyp": h, "spans": s}) + "\n")
        with open("/data/sweep_results.json", "w") as fp:
            json.dump(results, fp, indent=2)
        vol.commit()

        if tag == "base":
            drift = abs(corp - BASELINE_NORM)
            print(f"[sweep] SANITY: base norm {corp} vs expected {BASELINE_NORM} "
                  f"(drift {drift:.2f})", flush=True)
            if drift > 0.35:
                print("[sweep] *** SANITY GATE FAILED -- baseline did not reproduce. "
                      "Treat every other number in this sweep as void. ***", flush=True)

    print("\nSWEEP_RESULT " + json.dumps(results), flush=True)
    return results


@app.local_entrypoint()
def main():
    import json
    r = sweep.remote()
    print(json.dumps(r, indent=2) if isinstance(r, dict) else r)
