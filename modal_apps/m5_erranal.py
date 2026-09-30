"""m5_erranal.py — proper error autopsy of the NEW 30h champion (7.12 raw, FINDINGS §24).

Decodes dev-300 with sft30h adapter + lora30h LoRA (block-2, the champion config),
persists ALL (ref, hyp) pairs, then measures — not guesses — the failure structure:
  - S/I/D decomposition (alignment backtrace), global + per clip
  - 160-token-budget truncation: ref token length vs budget, hyp/ref word-length ratio
  - top substitution pairs + phoneme distance (g2p) -> homophone / sound-alike / miss
  - error rate by utterance third (does quality degrade along the clip?)
  - WER by ref-length quartile
  - degenerate repeats, empty hyps
  - worst-10 clips in full
Artifacts: /data/m5_hyps.json (all 300 pairs), /data/m5_analysis.json.

Run:  modal run --detach modal_apps/m5_erranal.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer", "g2p_en", "nltk")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-m5")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

FUNC_WORDS = set("the a an and or but of to in on at for with as by from is are was were "
                 "be been being am i you he she it we they him her them his my your our "
                 "their this that these those there here not no do does did have has had "
                 "will would can could shall should may might must if then so than too "
                 "very just now when what who how which where why all any some".split())


def _align(r, h):
    """DP alignment; returns ops list of (op, ref_word|None, hyp_word|None, ref_idx)."""
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1,
                          d[i-1][j-1] + (r[i-1] != h[j-1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (r[i-1] != h[j-1]):
            ops.append(("C" if r[i-1] == h[j-1] else "S", r[i-1], h[j-1], i-1)); i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i-1][j] + 1:
            ops.append(("D", r[i-1], None, i-1)); i -= 1
        else:
            ops.append(("I", None, h[j-1], max(0, i-1))); j -= 1
    return ops[::-1]


@app.function(image=img, gpu="A10G", timeout=3 * 3600, volumes={"/data": vol},
              memory=32768)
def autopsy(adapter_ckpt="/data/ctc_sft30h_best.pt", lora_ckpt="/data/lora30h_best.pt",
            out_prefix="m5"):
    import json, collections, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    assert len(dev) == 300
    dev = sorted(dev, key=lambda x: x["idx"])

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    res = set_peft_model_state_dict(model,
                                    torch.load(lora_ckpt, weights_only=False)["lora"])
    assert not res.unexpected_keys
    model.eval()
    st = torch.load(adapter_ckpt, weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(
                          model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    print(f"loaded ckpts: {adapter_ckpt} + {lora_ckpt} -> {out_prefix}", flush=True)

    # ---- decode all 300, persist everything ----
    pairs = []
    with torch.no_grad():
        for i, it in enumerate(dev):
            pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
            toks = block_decode(model, pre, block_length=2, denoising_steps=4,
                                threshold=0.95, max_blocks=80, use_mask=True)
            hyp = tok.decode([t for t in toks if t not in EOS_IDS],
                             skip_special_tokens=True).strip()
            ref_tok_len = len(tok.encode(it["text"]))
            pairs.append({"idx": it["idx"], "ref": it["text"], "hyp": hyp,
                          "ref_tok_len": ref_tok_len, "hyp_tok_len": len(toks),
                          "audio_frames": int(it["features"].shape[0])})
            if (i + 1) % 50 == 0:
                print(f"decode {i+1}/300", flush=True)
    with open(f"/data/{out_prefix}_hyps.json", "w") as fp:
        json.dump(pairs, fp)
    vol.commit()

    # ---- analysis (CPU) ----
    S = collections.Counter(); ncor = nsub = nins = ndel = 0
    sub_pairs = collections.Counter()
    third_err = [0, 0, 0]; third_tot = [0, 0, 0]
    func_err = func_tot = cont_err = cont_tot = 0
    per_clip = []
    trunc_suspects = []; repeats = []; empties = 0
    for p in pairs:
        r, h = p["ref"].split(), p["hyp"].split()
        ops = _align(r, h)
        e = sum(1 for o in ops if o[0] != "C")
        wer = e / max(1, len(r))
        per_clip.append({"idx": p["idx"], "wer": round(wer, 3), "ref_words": len(r),
                         "errs": e})
        for op, rw, hw, ri in ops:
            if op == "S": nsub += 1; sub_pairs[(rw, hw)] += 1
            elif op == "I": nins += 1
            elif op == "D": ndel += 1
            else: ncor += 1
            if op != "I":
                t = min(2, int(3 * ri / max(1, len(r))))
                third_tot[t] += 1
                if op != "C": third_err[t] += 1
                if rw in FUNC_WORDS:
                    func_tot += 1; func_err += op != "C"
                else:
                    cont_tot += 1; cont_err += op != "C"
        if not h: empties += 1
        if len(h) < 0.7 * len(r): trunc_suspects.append(p["idx"])
        for k in range(len(h) - 2):
            if h[k] == h[k+1] == h[k+2]:
                repeats.append(p["idx"]); break

    # phoneme distance on top substitution pairs (g2p; best-effort)
    phon = {"homophone_d0": 0, "close_d1_2": 0, "far_d3plus": 0, "n_scored": 0}
    top_subs = sub_pairs.most_common(200)
    try:
        from g2p_en import G2p
        g2p = G2p()
        def pdist(a, b):
            pa = [x for x in g2p(a) if x.strip() and not x[0].isdigit()]
            pb = [x for x in g2p(b) if x.strip() and not x[0].isdigit()]
            pa = [x.rstrip("012") for x in pa]; pb = [x.rstrip("012") for x in pb]
            n, m = len(pa), len(pb)
            d = list(range(m + 1))
            for i in range(1, n + 1):
                prev, d[0] = d[0], i
                for j in range(1, m + 1):
                    prev, d[j] = d[j], min(d[j] + 1, d[j-1] + 1,
                                           prev + (pa[i-1] != pb[j-1]))
            return d[m]
        for (rw, hw), c in top_subs:
            dd = pdist(rw, hw)
            phon["n_scored"] += c
            if dd == 0: phon["homophone_d0"] += c
            elif dd <= 2: phon["close_d1_2"] += c
            else: phon["far_d3plus"] += c
    except Exception as ex:  # noqa
        phon["error"] = str(ex)[:200]

    tot_ref = ncor + nsub + ndel
    per_clip_sorted = sorted(per_clip, key=lambda x: -x["wer"])
    worst = []
    for w in per_clip_sorted[:10]:
        p = next(x for x in pairs if x["idx"] == w["idx"])
        worst.append({**w, "ref": p["ref"], "hyp": p["hyp"]})
    qs = sorted(per_clip, key=lambda x: x["ref_words"])
    quart = []
    for q in range(4):
        seg = qs[q * len(qs)//4:(q+1) * len(qs)//4]
        quart.append({"ref_words_range": [seg[0]["ref_words"], seg[-1]["ref_words"]],
                      "mean_wer": round(sum(x["wer"] for x in seg)/len(seg), 4)})
    over_budget = [p["idx"] for p in pairs if p["ref_tok_len"] > 160]

    out = {
        "n": 300,
        "raw_macro_wer": round(100 * sum(c["wer"] for c in per_clip)/300, 2),
        "op_counts": {"correct": ncor, "sub": nsub, "ins": nins, "del": ndel},
        "op_rates_pct_of_ref": {"sub": round(100*nsub/tot_ref, 2),
                                "ins": round(100*nins/tot_ref, 2),
                                "del": round(100*ndel/tot_ref, 2)},
        "err_by_third_pct": [round(100*third_err[t]/max(1, third_tot[t]), 2)
                             for t in range(3)],
        "func_vs_content_err_pct": {"function": round(100*func_err/max(1, func_tot), 2),
                                    "content": round(100*cont_err/max(1, cont_tot), 2)},
        "wer_by_ref_len_quartile": quart,
        "top_sub_pairs": [[f"{rw}->{hw}", c] for (rw, hw), c in sub_pairs.most_common(30)],
        "phoneme_classes_top200subs": phon,
        "clips_zero_err": sum(1 for c in per_clip if c["errs"] == 0),
        "clips_over_token_budget_160": over_budget,
        "truncation_suspects_hyp_lt_70pct": trunc_suspects,
        "repeat_loop_clips": repeats,
        "empty_hyps": empties,
        "worst_10": worst,
    }
    with open(f"/data/{out_prefix}_analysis.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps({k: v for k, v in out.items() if k not in ("worst_10", "top_sub_pairs")},
                     indent=2), flush=True)
    print(f"[done] {out_prefix}_analysis.json + {out_prefix}_hyps.json", flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = autopsy.spawn()
    print(f"spawned m5 server-side: {fc.object_id}")


@app.local_entrypoint()
def old_champion():
    # same autopsy on the OLD champion for the paired new-vs-old error comparison
    fc = autopsy.spawn(adapter_ckpt="/data/ctc_ctc_stageAce_best.pt",
                       lora_ckpt="/data/stageB_best.pt", out_prefix="m5old")
    print(f"spawned m5old server-side: {fc.object_id}")
