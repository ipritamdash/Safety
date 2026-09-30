"""bench_eval.py — run OUR 10h system on the exact Qwen3-ASR / MDM-ASR benchmark sets.

Apples-to-apples on PROTOCOL (not on training scale): same test splits, same Whisper
English normalizer, corpus-level WER (total edits / total ref words, like the Open ASR
Leaderboard). It is NOT scale-fair — ours is a 10h proof-of-concept vs thousands-of-hours
production systems — so read the numbers as "where a 10h POC lands on the same ruler."

Two stages, each on its own proven image (avoids qwen-asr vs transformers dep conflicts):
  1. extract_all : Qwen3-ASR-0.6B encoder features (SAME forward-hook path as training,
                   max_new_tokens=1 fast path) for n clips/set -> /data/bench_<tag>.pt
  2. decode_all  : adapter (ctc_ctc_stageAce_best) + Stage-B LoRA (stageB_best) block-decode
                   -> Whisper-normalize -> corpus WER, with per-clip decode timing.

Sanity:  modal run modal_apps/bench_eval.py::sanity          (30 clips/set — cheap; prints
         measured decode time so the full-run cost can be projected before spending)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

enc_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub",
                 "torchcodec")
    .add_local_python_source("qwen_sdar")
)
dec_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper-normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-bench")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# Same 5 English short-form sets MDM-ASR reports. text_key/config are best-known Open-ASR
# paths; extract_all try/excepts each so a wrong path is reported, not fatal.
DATASETS = {
    "librispeech_clean": {"path": "librispeech_asr", "config": "clean", "split": "test", "text": "text"},
    "librispeech_other": {"path": "librispeech_asr", "config": "other", "split": "test", "text": "text"},
    "voxpopuli":         {"path": "facebook/voxpopuli", "config": "en", "split": "test", "text": "normalized_text"},
    "ami":               {"path": "edinburghcstr/ami", "config": "ihm", "split": "test", "text": "text"},
    "earnings22":        {"path": "distil-whisper/earnings22", "config": "chunked", "split": "test", "text": "transcription"},
}
# fall back through these if a set's declared text field is absent/empty (dataset schemas vary)
TEXT_KEYS = ("text", "transcription", "sentence", "normalized_text", "raw_text")
# reference numbers from results.md (leaderboard) + MDM-ASR paper (arXiv 2602.18952)
QWEN06 = {"librispeech_clean": 1.69, "librispeech_other": 3.97, "ami": 10.57, "earnings22": 10.72, "voxpopuli": 6.8}
MDM    = {"librispeech_clean": 1.8,  "librispeech_other": 3.6,  "ami": 12.2,  "earnings22": 10.7,  "voxpopuli": 6.0}


@app.function(image=enc_image, gpu="T4", timeout=3*3600, volumes={"/data": vol}, memory=16384)
def extract_all(caps):
    """Extract encoder features per set. caps maps tag -> max clips (0 = the whole split)."""
    import time, torch
    from datasets import load_dataset, Audio
    from qwen_asr import Qwen3ASRModel
    from qwen_sdar.encoder import QWEN_REPO, QWEN_REVISION, _find_torch_module, ENCODER_MODULE

    qm = Qwen3ASRModel.from_pretrained(QWEN_REPO, revision=QWEN_REVISION, dtype=torch.bfloat16,
                                       device_map="cuda:0", max_new_tokens=1)
    core = _find_torch_module(qm)
    enc = dict(core.named_modules())[ENCODER_MODULE]

    report = {}
    for tag, limit in caps.items():
        spec = DATASETS[tag]
        try:
            ds = load_dataset(spec["path"], spec["config"], split=spec["split"], streaming=True)
            ds = ds.cast_column("audio", Audio(decode=True, sampling_rate=16000))
            items, t0, frames = [], time.time(), 0
            for s in ds:
                txt = s.get(spec["text"]) or next((s[k] for k in TEXT_KEYS if s.get(k)), "")
                if not txt.strip():
                    continue
                arr, sr = s["audio"]["array"], s["audio"]["sampling_rate"]
                cap = {}
                h = enc.register_forward_hook(lambda m, i_, o: cap.setdefault("o", o))
                qm.transcribe(audio=(arr, sr))
                h.remove()
                o = cap["o"]
                f = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
                f = f.squeeze(0).to(torch.float16).cpu()
                frames += f.shape[0]
                items.append({"features": f, "text": txt.lower()})
                if limit and len(items) >= limit:
                    break
            torch.save(items, f"/data/bench_{tag}.pt"); vol.commit()
            report[tag] = {"ok": True, "clips": len(items), "avg_frames": round(frames/max(1, len(items)), 1),
                           "extract_s": round(time.time()-t0, 1)}
            print(f"[{tag}] {report[tag]}", flush=True)
        except Exception as e:
            report[tag] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"[{tag}] FAILED {report[tag]['error']}", flush=True)
    return report


@app.function(image=dec_image, gpu="A10G", timeout=6*3600, volumes={"/data": vol}, memory=32768)
def decode_all(tags):
    """Block-decode each set through adapter+LoRA, corpus WER with the Whisper normalizer."""
    import os, json, time, torch, jiwer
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
    lst = torch.load("/data/stageB_best.pt", weights_only=False)
    set_peft_model_state_dict(model, lst["lora"]); model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    st = torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=H,
                      target_rms=measure_embedding_rms(embed.weight)).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    print(f"LoRA ep{lst.get('epoch')} devCE {lst.get('dev_ce')} | adapter ep{st.get('epoch')} devCE {st.get('dev_ce')}", flush=True)
    norm = EnglishTextNormalizer()

    def decode(feats):
        pre = adapter(feats.cuda().float()).unsqueeze(0).to(torch.bfloat16)
        toks = block_decode(model, pre, block_length=4, denoising_steps=4,
                            threshold=0.95, max_blocks=40, use_mask=True)  # SDPA: no per-length recompile
        return tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()

    summary = {}
    with torch.no_grad():
        for tag in tags:
            path = f"/data/bench_{tag}.pt"
            if not os.path.exists(path):
                summary[tag] = {"ok": False, "error": "no features"}; continue
            clips = torch.load(path, weights_only=False)
            refs, hyps, rows, t0, dt = [], [], [], time.time(), []
            for it in clips:
                c0 = time.time()
                hyp = decode(it["features"])
                dt.append(time.time()-c0)
                r, hh = norm(it["text"]), norm(hyp)
                if not r.strip():
                    continue
                refs.append(r); hyps.append(hh)
                rows.append({"ref": r[:90], "hyp": hh[:90]})
            wer = jiwer.wer(refs, hyps) if refs else None
            summary[tag] = {"ok": True, "n": len(refs), "wer": round(wer*100, 2) if wer is not None else None,
                            "sec_per_clip": round(sum(dt)/max(1, len(dt)), 2),
                            "total_s": round(time.time()-t0, 1), "rows": rows[:4]}
            with open(f"/data/bench_{tag}_result.json", "w") as fp:
                json.dump({**summary[tag], "all_rows_n": len(refs)}, fp, indent=2)
            vol.commit()
            print(f"[{tag}] WER {summary[tag]['wer']}%  n={summary[tag]['n']}  {summary[tag]['sec_per_clip']}s/clip", flush=True)
    return summary


def _load_system(torch, lora_ckpt="/data/stageB_best.pt", adapter_ckpt="/data/ctc_ctc_stageAce_best.pt"):
    """Load frozen decoder + Stage-B LoRA + frozen adapter. Returns (model, tok, adapter)."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    set_peft_model_state_dict(model, torch.load(lora_ckpt, weights_only=False)["lora"])
    model.eval()
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(torch.load(adapter_ckpt, weights_only=False)["adapter"])
    adapter.eval()
    return model, tok, adapter


@app.function(image=dec_image, gpu="A10G", timeout=2400, volumes={"/data": vol}, memory=32768)
def ablation(n=80, lora_ckpt="/data/stageBvar_best.pt", adapter_ckpt="/data/ctc_ctc_stageAce_best.pt"):
    """Fast-decode ablation on the variable-mask Stage B checkpoint. On the SAME clips, answers:
    (1) does whole-canvas parallel decode add value over the raw CTC front-end, and (2) does
    ReMDM un-freezing repair the word duplication that killed the earlier 47% canvas run?

    Per config it reports: corpus WER (Whisper-normalized), adjacent-token DUP rate (the mechanism
    we attack), and s/clip. Mandatory attribution baseline = `ctc0`, the raw CTC readout at 0
    diffusion steps — a canvas config only "works" if it beats ctc0 WER without the duplication.
    `block4` is the within-model incumbent to beat. Read-only inference."""
    import json, time, torch, jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import block_decode, canvas_decode, ctc_greedy_ids, EOS_IDS
    model, tok, adapter = _load_system(torch, lora_ckpt, adapter_ckpt)
    E = model.get_input_embeddings().weight.detach().float()
    norm = EnglishTextNormalizer()
    clips = torch.load("/data/bench_librispeech_clean.pt", weights_only=False)[:n]
    print(f"ablation on {len(clips)} clips | lora={lora_ckpt}", flush=True)

    def detok(ids):
        return tok.decode([t for t in ids if t not in EOS_IDS], skip_special_tokens=True).strip()

    def dup_rate(ids):  # fraction of adjacent-equal tokens = the duplication signal
        xs = [t for t in ids if t not in EOS_IDS]
        return sum(a == b for a, b in zip(xs, xs[1:])) / max(1, len(xs) - 1)

    # name -> decode fn(pre, L, draft). ctc0 = raw CTC floor; block4 = within-model incumbent.
    CFG = {
        "ctc0":      lambda pre, L, d: d,
        "uni_frz8":  lambda pre, L, d: canvas_decode(model, pre, L, 8,  seed_ids=None, use_mask=True, schedule="uniform"),
        "cos_frz8":  lambda pre, L, d: canvas_decode(model, pre, L, 8,  seed_ids=None, use_mask=True, schedule="cosine"),
        "cos_frz16": lambda pre, L, d: canvas_decode(model, pre, L, 16, seed_ids=None, use_mask=True, schedule="cosine"),
        "cos_rem4":  lambda pre, L, d: canvas_decode(model, pre, L, 4,  seed_ids=None, use_mask=True, schedule="cosine", remask="remdm"),
        "cos_rem8":  lambda pre, L, d: canvas_decode(model, pre, L, 8,  seed_ids=None, use_mask=True, schedule="cosine", remask="remdm"),
        "cos_rem16": lambda pre, L, d: canvas_decode(model, pre, L, 16, seed_ids=None, use_mask=True, schedule="cosine", remask="remdm"),
        "block4":    lambda pre, L, d: block_decode(model, pre, block_length=4, denoising_steps=4, threshold=0.95, max_blocks=40, use_mask=True),
    }
    out = {}
    with torch.no_grad():
        for name, fn in CFG.items():
            refs, hyps, times, dups = [], [], [], []
            for it in clips:
                pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
                draft = ctc_greedy_ids(pre, E); L = max(1, len(draft) + 2)
                t0 = time.time(); ids = fn(pre, L, draft); dt = time.time() - t0
                r, h = norm(it["text"]), norm(detok(ids))
                if not r.strip():
                    continue
                refs.append(r); hyps.append(h); times.append(dt); dups.append(dup_rate(ids))
            out[name] = {"wer": round(jiwer.wer(refs, hyps) * 100, 2),
                         "dup": round(sum(dups) / len(dups) * 100, 2),
                         "s_per_clip": round(sum(times) / len(times), 2), "n": len(refs)}
            print(f"[{name:>9}] WER {out[name]['wer']:>6}%  dup {out[name]['dup']:>5}%  "
                  f"{out[name]['s_per_clip']:>5}s/clip", flush=True)
    with open("/data/ablation_remdm.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\n==== FAST-DECODE ABLATION ====\n" + json.dumps(out, indent=2), flush=True)
    return out


def _report(ext, dec, title):
    print(f"\n==== {title} ====")
    print(f"{'set':<20}{'ours%':>9}{'Qwen0.6B':>10}{'MDM':>7}{'n':>7}{'s/clip':>8}")
    for tag in DATASETS:
        d, e = dec.get(tag, {}), ext.get(tag, {})
        if not d.get("ok") or d.get("wer") is None:
            print(f"{tag:<20}{'--':>9}  {e.get('error', d.get('error', 'no clips'))[:40]}"); continue
        print(f"{tag:<20}{d['wer']:>9}{QWEN06.get(tag, 0):>10}{MDM.get(tag, 0):>7}"
              f"{d['n']:>7}{d['sec_per_clip']:>8}")


@app.local_entrypoint()
def sanity(n: int = 30):
    tags = list(DATASETS.keys())
    ext = extract_all.remote({t: n for t in tags})
    dec = decode_all.remote([t for t in tags if ext.get(t, {}).get("ok")])
    _report(ext, dec, f"SANITY ({n} clips/set)")


@app.local_entrypoint()
def run():
    # full LibriSpeech test-clean/other (0 = whole split); first-500-clip subsample of
    # the out-of-domain sets (labelled as subsamples, not full-set figures).
    caps = {"librispeech_clean": 0, "librispeech_other": 0,
            "voxpopuli": 500, "ami": 500, "earnings22": 500}
    ext = extract_all.remote(caps)
    dec = decode_all.remote([t for t in caps if ext.get(t, {}).get("ok")])
    _report(ext, dec, "BENCHMARK: full LibriSpeech test + 500-clip OOD subsamples")


@app.local_entrypoint()
def run_ablation(n: int = 80):
    # fast-decode ablation: does ReMDM un-freezing fix canvas duplication vs the CTC floor + block4
    print(ablation.remote(n=n))


@app.local_entrypoint()
def decode_only():
    # re-decode the already-extracted features on the volume (no re-extraction), with the fix
    tags = list(DATASETS.keys())
    dec = decode_all.remote(tags)
    _report({}, dec, "BENCHMARK: full LibriSpeech test + 500-clip OOD subsamples")
