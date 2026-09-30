"""diag_outputs.py — deep error decomposition of the benchmarked system's decoded outputs.

Re-decodes a length-stratified sample of LibriSpeech test with the fixed-50% Stage-B model
(block-4, the benchmarked config) and reports, per set:
  - corpus WER with a Substitution/Deletion/Insertion breakdown (which error type dominates);
  - the CTC-readout (adapter alone, no decoder) WER floor and its S/D/I, so we can attribute
    how much error is the adapter vs what the decoder fixes/introduces;
  - hyp/ref length ratio, truncation and over-generation rates (length/EOS behaviour);
  - WER by reference length (does accuracy fall on longer utterances);
  - normalized vs raw WER (how much is formatting, not acoustics);
  - the worst clips (ref / hyp / ctc) for qualitative inspection.
Read-only inference.

Run:  modal run modal_apps/diag_outputs.py::run
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper-normalizer", "wordfreq")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-diag")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, gpu="A10G", timeout=3600, volumes={"/data": vol}, memory=32768)
def diagnose(n_clean=200, n_other=150):
    import json, torch, jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, ctc_greedy_ids, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    set_peft_model_state_dict(model, torch.load("/data/stageB_best.pt", weights_only=False)["lora"])
    model.eval()
    H = model.config.hidden_size
    E = model.get_input_embeddings().weight.detach().float()
    adapter = Adapter(in_dim=1024, out_dim=H,
                      target_rms=measure_embedding_rms(model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)["adapter"])
    adapter.eval()
    norm = EnglishTextNormalizer()

    def detok(ids):
        return tok.decode([t for t in ids if t not in EOS_IDS], skip_special_tokens=True).strip()

    def sdi(refs, hyps):
        o = jiwer.process_words(refs, hyps)
        e = o.substitutions + o.deletions + o.insertions
        return {"wer": round(o.wer * 100, 2), "S": o.substitutions, "D": o.deletions,
                "I": o.insertions, "H": o.hits,
                "S%": round(100 * o.substitutions / max(1, e), 1),
                "D%": round(100 * o.deletions / max(1, e), 1),
                "I%": round(100 * o.insertions / max(1, e), 1)}

    def analyze(tag, n):
        clips = torch.load(f"/data/bench_{tag}.pt", weights_only=False)
        clips = sorted(clips, key=lambda c: c["features"].shape[0])           # length-stratified sample
        idx = sorted({int(i * (len(clips) - 1) / (n - 1)) for i in range(min(n, len(clips)))})
        sample = [clips[i] for i in idx]
        rows = []
        with torch.no_grad():
            for it in sample:
                pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
                hyp = detok(block_decode(model, pre, block_length=4, denoising_steps=4,
                                         threshold=0.95, max_blocks=40, use_mask=True))
                ctc = tok.decode(ctc_greedy_ids(pre, E), skip_special_tokens=True).strip()
                r, h, c = norm(it["text"]), norm(hyp), norm(ctc)
                if not r.strip():
                    continue
                rows.append({"ref": r, "hyp": h, "ctc": c,
                             "ref_raw": it["text"].lower().strip(), "hyp_raw": hyp.lower().strip()})
        refs = [x["ref"] for x in rows]; hyps = [x["hyp"] for x in rows]; ctcs = [x["ctc"] for x in rows]
        ratios = [len(x["hyp"].split()) / max(1, len(x["ref"].split())) for x in rows]
        trunc = sum(1 for x in rows if len(x["hyp"].split()) < 0.8 * len(x["ref"].split()))
        over = sum(1 for x in rows if len(x["hyp"].split()) > 1.2 * len(x["ref"].split()))
        bins = {"<10": [], "10-20": [], "20-30": [], "30+": []}
        for x in rows:
            w = len(x["ref"].split())
            bins["<10" if w < 10 else "10-20" if w < 20 else "20-30" if w < 30 else "30+"].append(x)
        by_len = {b: {"wer": round(jiwer.wer([y["ref"] for y in v], [y["hyp"] for y in v]) * 100, 2), "n": len(v)}
                  for b, v in bins.items() if v}
        worst = sorted(rows, key=lambda x: jiwer.wer(x["ref"], x["hyp"]), reverse=True)[:12]
        return {"n": len(rows),
                "final_decode": sdi(refs, hyps),
                "ctc_floor": sdi(refs, ctcs),
                "raw_wer_no_normalizer": round(jiwer.wer([x["ref_raw"] for x in rows],
                                                         [x["hyp_raw"] for x in rows]) * 100, 2),
                "len_ratio_mean_hyp_over_ref": round(sum(ratios) / len(ratios), 3),
                "truncation_rate_pct": round(100 * trunc / len(rows), 1),
                "overgen_rate_pct": round(100 * over / len(rows), 1),
                "wer_by_reflen": by_len,
                "worst_clips": [{"ref": w["ref"][:120], "hyp": w["hyp"][:120], "ctc": w["ctc"][:120]}
                                for w in worst]}

    out = {}
    for tag, n in [("librispeech_clean", n_clean), ("librispeech_other", n_other)]:
        out[tag] = analyze(tag, n)
        print(f"\n==== {tag} ====\n" + json.dumps(out[tag], indent=2), flush=True)
    with open("/data/diag_outputs.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def run(n_clean: int = 200, n_other: int = 150):
    print(diagnose.remote(n_clean=n_clean, n_other=n_other))


@app.function(image=img, gpu="A10G", timeout=3600, volumes={"/data": vol}, memory=32768)
def deepdive(n=150, n_sweep=30):
    """Settle the remaining hypotheses with evidence, on LibriSpeech test-clean:
      - feature/prefix frames-per-word (is the audio prefix over-downsampled?);
      - substitution categorization (real-word vs garbage; near-miss edit<=2; function vs content);
      - subword-duplication clip rate (a diffusion-decode artifact);
      - decode headroom (block-4/4-steps vs block-2 vs block-4/8-steps).
    """
    import json, re, torch, jiwer
    from wordfreq import zipf_frequency
    from whisper_normalizer.english import EnglishTextNormalizer
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    set_peft_model_state_dict(model, torch.load("/data/stageB_best.pt", weights_only=False)["lora"])
    model.eval()
    H = model.config.hidden_size
    adapter = Adapter(in_dim=1024, out_dim=H,
                      target_rms=measure_embedding_rms(model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)["adapter"])
    adapter.eval()
    norm = EnglishTextNormalizer()

    def detok(ids):
        return tok.decode([t for t in ids if t not in EOS_IDS], skip_special_tokens=True).strip()

    STOP = set(("a an the is am are was were be been being do does did have has had will would shall can "
                "could may might must to of in on at for and or but nor so with as by from into onto that "
                "this these those it its he she they we you i me him her them his hers their your our my "
                "mine not no").split())

    def lev(a, b):
        if a == b:
            return 0
        n2 = len(b); dp = list(range(n2 + 1))
        for i in range(1, len(a) + 1):
            prev = dp[0]; dp[0] = i
            for j in range(1, n2 + 1):
                cur = dp[j]; dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
        return dp[n2]

    clips = torch.load("/data/bench_librispeech_clean.pt", weights_only=False)
    clips = sorted(clips, key=lambda c: c["features"].shape[0])
    idx = sorted({int(i * (len(clips) - 1) / (n - 1)) for i in range(min(n, len(clips)))})
    sample = [clips[i] for i in idx]

    refs, hyps, fpw_feat, fpw_prefix, dup_clips = [], [], [], [], 0
    with torch.no_grad():
        for it in sample:
            feat = it["features"]; tf = feat.shape[0]
            pre = adapter(feat.cuda().float()).unsqueeze(0).to(torch.bfloat16); tp = pre.shape[1]
            hyp = detok(block_decode(model, pre, 4, 4, 0.95, 40, use_mask=True))
            r, h = norm(it["text"]), norm(hyp)
            if not r.strip():
                continue
            rw = max(1, len(r.split()))
            fpw_feat.append(tf / rw); fpw_prefix.append(tp / rw)
            refs.append(r); hyps.append(h)
            if re.search(r"\b(\w+)\s+\1\b", h) or re.search(r"(\w{3,})\1", h):   # dup word / repeated substring
                dup_clips += 1

    o = jiwer.process_words(refs, hyps)
    subs = []
    for i, al in enumerate(o.alignments):
        R, Hh = o.references[i], o.hypotheses[i]
        for ch in al:
            if ch.type == "substitute":
                for a, b in zip(R[ch.ref_start_idx:ch.ref_end_idx], Hh[ch.hyp_start_idx:ch.hyp_end_idx]):
                    subs.append((a, b))
    ns = max(1, len(subs))
    real = sum(1 for a, b in subs if zipf_frequency(b, "en") > 0)
    near = sum(1 for a, b in subs if lev(a, b) <= 2)
    func = sum(1 for a, b in subs if a in STOP or b in STOP)
    garbage = sum(1 for a, b in subs if lev(a, b) > 2 and zipf_frequency(b, "en") == 0
                  and a not in STOP and b not in STOP)

    def mean(x):
        return round(sum(x) / max(1, len(x)), 2)

    def sweep_wer(fn):
        rr, hh = [], []
        with torch.no_grad():
            for it in sample[:n_sweep]:
                pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
                r = norm(it["text"])
                if not r.strip():
                    continue
                rr.append(r); hh.append(norm(detok(fn(pre))))
        return round(jiwer.wer(rr, hh) * 100, 2)

    out = {"n": len(refs), "overall_wer": round(o.wer * 100, 2),
           "frames_per_word_feature": mean(fpw_feat),
           "frames_per_word_prefix_after_2x_downsample": mean(fpw_prefix),
           "subword_dup_clip_rate_pct": round(100 * dup_clips / max(1, len(refs)), 1),
           "substitutions": {"count": len(subs),
                             "real_english_hyp_pct": round(100 * real / ns, 1),
                             "near_miss_editdist_le2_pct": round(100 * near / ns, 1),
                             "function_word_pct": round(100 * func / ns, 1),
                             "content_far_garbage_pct": round(100 * garbage / ns, 1)},
           "decode_headroom": {
               "block4_4steps_current": sweep_wer(lambda p: block_decode(model, p, 4, 4, 0.95, 40, use_mask=True)),
               "block2_4steps": sweep_wer(lambda p: block_decode(model, p, 2, 4, 0.95, 40, use_mask=True)),
               "block4_8steps": sweep_wer(lambda p: block_decode(model, p, 4, 8, 0.95, 40, use_mask=True))}}
    print(json.dumps(out, indent=2), flush=True)
    with open("/data/deepdive.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def dive(n: int = 150):
    print(deepdive.remote(n=n))


@app.function(image=img, gpu="A10G", timeout=1800, volumes={"/data": vol}, memory=32768)
def speed(n=100):
    """Measure exact decode throughput: real output tokens per wall-clock second (block-4,
    the benchmarked config), on an A10G, batch-1. First 3 clips are warmup (excluded).
    RTFx (x real-time) uses audio_seconds = feature_frames / 12.5 (Qwen AuT's ~12.5 Hz rate)."""
    import json, time, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    set_peft_model_state_dict(model, torch.load("/data/stageB_best.pt", weights_only=False)["lora"])
    model.eval()
    H = model.config.hidden_size
    adapter = Adapter(in_dim=1024, out_dim=H,
                      target_rms=measure_embedding_rms(model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)["adapter"])
    adapter.eval()

    clips = torch.load("/data/bench_librispeech_clean.pt", weights_only=False)
    clips = sorted(clips, key=lambda c: c["features"].shape[0])
    idx = sorted({int(i * (len(clips) - 1) / (n - 1)) for i in range(min(n, len(clips)))})
    sample = [clips[i] for i in idx]

    tok_total, t_total, frames_total = 0, 0.0, 0
    with torch.no_grad():
        for i, it in enumerate(sample):
            pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
            t0 = time.time()
            ids = block_decode(model, pre, 4, 4, 0.95, 40, use_mask=True)
            torch.cuda.synchronize()
            dt = time.time() - t0
            if i < 3:                                     # warmup: exclude first calls
                continue
            tok_total += len([t for t in ids if t not in EOS_IDS])
            t_total += dt
            frames_total += it["features"].shape[0]
    nclips = len(sample) - 3
    audio_s = frames_total / 12.5
    out = {"clips_timed": nclips, "total_output_tokens": tok_total,
           "total_decode_s": round(t_total, 2),
           "tokens_per_sec": round(tok_total / t_total, 2),
           "mean_s_per_clip": round(t_total / nclips, 3),
           "mean_tokens_per_clip": round(tok_total / nclips, 1),
           "approx_RTFx_x_realtime": round(audio_s / t_total, 2)}
    print(json.dumps(out, indent=2), flush=True)
    with open("/data/speed.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def speedrun(n: int = 100):
    print(speed.remote(n=n))
