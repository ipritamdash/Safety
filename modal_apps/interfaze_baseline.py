"""interfaze_baseline.py — run interfaze-ai/diffusion-gemma-asr-small on OUR test-clean set.

WHY THIS EXISTS. Interfaze published 6.6% WER on LibriSpeech test-clean, but their model card
does not state utterance count, and this project has a prior (unverified-here) note that their
number came from ~100 utterances. Rather than compare our full-set number against theirs, we run
THEIR model, unmodified, on our own full 2,620-clip test-clean set, scored with our own exact
convention (train/wer.py corpus_wer, Whisper normalisation) -- a genuinely fair comparison.

THE MODEL. 42M-parameter adapter on a frozen 26B DiffusionGemma backbone + frozen Whisper-small
encoder. baselines/interfaze/{model,audio,inference}.py are their code, UNMODIFIED, pulled
2026-08-06 from the HF repo. We call their load()/transcribe() directly -- no reimplementation,
so there is no risk of us silently changing their model's behaviour.

SIZE. 26B backbone needs ~52GB in bf16 before KV cache -- A100-80GB is the minimum GPU here,
NOT the A100-40GB used everywhere else in this project. Passed explicitly as "A100-80GB".

PILOT FIRST. cost_pilot() runs a small clip count and reports real per-clip wall time, so the
full 2,620-clip cost can be extrapolated from a measurement instead of a guess. Standard project
discipline: buy the cheapest evidence before the real spend.

DATA. Interfaze's encoder is Whisper, not our Qwen3-ASR, so our cached features are useless here
-- this needs RAW audio. Pulled from OpenSLR directly (the canonical source; the HF `datasets`
library's `librispeech_asr` repo is script-based and no longer loadable under current `datasets`
versions), matched to OUR reference texts by exact string match so the eval set is provably the
same clips we score everything else against.
"""
import os
import modal

app = modal.App("interfaze-baseline")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

_GPU = "A100-80GB"          # NOT the project default -- this model needs it

SPLITS = {
    "testclean": ("/data/test_clean_feats.pt",  "/data/LibriSpeech/test-clean", 2620),
    "testother": ("/data/test_other_feats.pt",  "/data/LibriSpeech/test-other", 2939),
    "fleurs":    ("/data/test_fleurs_feats.pt", "/data/FLEURS/test",             647),
}

img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "git", "wget")    # soundfile native dep + git-url pip install + fetch
    .pip_install(
        "torch", "peft>=0.13.0", "soundfile", "librosa", "numpy", "huggingface_hub",
        "git+https://github.com/huggingface/transformers.git",   # pinned by upstream requirements.txt
        "jiwer==4.0.0", "whisper_normalizer==0.1.15",
    )
    .add_local_python_source("baselines")
)


def corpus_wer(pairs, nrm):
    """Byte-identical to train/wer.py::corpus_wer -- inlined because train/ is not a package
    and Modal's local-source bundling needs one. Whisper-normalised, reference-polarity
    filtered, corpus-pooled: the SAME convention as every other scoring path in this project."""
    import jiwer
    edits = words = 0
    for ref, hyp in pairs:
        r, h = nrm(ref), nrm(hyp)
        if not r.strip():
            continue
        o = jiwer.process_words([r], [h])
        edits += o.substitutions + o.deletions + o.insertions
        words += len(r.split())
    return 100.0 * edits / max(words, 1)


@app.function(image=img, gpu=_GPU, timeout=3 * 3600, volumes={"/data": vol}, memory=65536)
def run(n: int = 20, tag: str = "interfaze_pilot", split: str = "testclean"):
    """Load Interfaze's model unmodified, transcribe n clips matched to our own reference set,
    score with our own convention, report per-clip timing for cost extrapolation."""
    import json
    import time

    import torch
    from whisper_normalizer.english import EnglishTextNormalizer

    import sys
    # Their inference.py does bare `from model import ...` / `from audio import ...` --
    # written to run from inside the same directory as model.py/audio.py, not as a package.
    # Adding their directory to sys.path resolves those bare imports without touching their
    # code at all.
    sys.path.insert(0, "/root/baselines/interfaze")
    from inference import load, transcribe

    assert split in SPLITS, f"unknown split {split!r}; have {sorted(SPLITS)}"
    _feats, _audio_root, _expect = SPLITS[split]
    ref_texts = {}
    if split == "testclean":
        # Only the legacy test-clean path pairs clips against our own stored reference set.
        # Other splits read each clip's transcript directly, so loading the feature file
        # there would assert on a large artifact nothing goes on to use.
        ours = torch.load(_feats, weights_only=False)
        assert len(ours) == _expect, (
            f"{_feats} has {len(ours)} clips, expected {_expect} for {split}")
        ref_texts = {c["text"].strip(): c for c in ours}
        print(f"[interfaze] our reference set: {len(ours)} clips", flush=True)

    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download("interfaze-ai/diffusion-gemma-asr-small", "diffusion_asr_small.pt")
    print(f"[interfaze] adapter checkpoint at {ckpt}", flush=True)

    print("[interfaze] loading model (26B backbone, first call downloads it)...", flush=True)
    t0 = time.time()
    model, tok, fe = load(ckpt=ckpt)
    print(f"[interfaze] model loaded in {time.time() - t0:.0f}s", flush=True)

    print("[interfaze] fetching LibriSpeech test-clean from OpenSLR (canonical source; the "
          "datasets-library `librispeech_asr` repo is script-based and no longer loadable "
          "under current `datasets` versions)...", flush=True)
    import glob
    import subprocess
    import tarfile

    # test-other and FLEURS audio are already materialised on the volume in LibriSpeech
    # layout, so only test-clean needs the OpenSLR fetch.
    if os.path.isdir(_audio_root):
        trans_files = glob.glob(f"{_audio_root}/*/*/*.trans.txt")
        print(f"[interfaze] using volume audio {_audio_root}: "
              f"{len(trans_files)} transcript files", flush=True)
        root = None
    else:
        root = "/tmp/librispeech"
    if root and not os.path.isdir(f"{root}/LibriSpeech/test-clean"):
        os.makedirs(root, exist_ok=True)
        subprocess.run(["wget", "-q", "-O", f"{root}/test-clean.tar.gz",
                        "https://www.openslr.org/resources/12/test-clean.tar.gz"], check=True)
        print("[interfaze] downloaded, extracting...", flush=True)
        with tarfile.open(f"{root}/test-clean.tar.gz") as tf:
            tf.extractall(root)
    if root:
        trans_files = glob.glob(f"{root}/LibriSpeech/test-clean/*/*/*.trans.txt")
        print(f"[interfaze] {len(trans_files)} transcript files found", flush=True)

    import soundfile as sf
    matched = []
    if split == "testclean":
        # Legacy path, kept byte-for-byte because it produced the published test-clean row:
        # each clip is paired by exact text equality with our own stored reference set, which
        # guaranteed the two systems saw the same utterances.
        for tf_path in trans_files:
            if len(matched) >= n:
                break
            d = os.path.dirname(tf_path)
            for line in open(tf_path):
                utt_id, txt = line.strip().split(" ", 1)
                for our_txt in list(ref_texts.keys()):
                    if our_txt.upper() == txt.strip().upper():
                        wav, sr = sf.read(os.path.join(d, f"{utt_id}.flac"))
                        matched.append((our_txt, wav, sr))
                        del ref_texts[our_txt]
                        break
                if len(matched) >= n:
                    break
        print(f"[interfaze] matched {len(matched)}/{n} requested clips", flush=True)
        assert len(matched) >= max(1, n // 2), (
            f"only matched {len(matched)} of {n} -- text-matching is failing, stop before "
            f"wasting GPU time")
    else:
        # Every other split reads each clip's own transcript directly. The text-matching
        # above silently drops any clip whose stored reference differs from the corpus
        # transcript by so much as punctuation: it lost 1 clip on test-other and 297 of 647
        # on FLEURS, and its >= n//2 assertion was loose enough to let that pass as a
        # complete run. Reading the transcripts is also what every other system in the table
        # does, so the references are identical across rows by construction.
        for tf_path in sorted(trans_files):
            d = os.path.dirname(tf_path)
            for line in open(tf_path):
                utt_id, txt = line.strip().split(" ", 1)
                wav, sr = sf.read(os.path.join(d, f"{utt_id}.flac"))
                matched.append((txt.strip(), wav, sr))
        print(f"[interfaze] enumerated {len(matched)} clips from {len(trans_files)} "
              f"transcript files", flush=True)
        assert len(matched) == _expect, (
            f"enumerated {len(matched)} clips for split {split!r}, expected {_expect}; "
            f"a partial split is not comparable with the other rows")

    nrm = EnglishTextNormalizer()
    pairs, timings = [], []
    for i, (ref, wav, sr) in enumerate(matched):
        import numpy as np
        wav = np.asarray(wav, dtype=np.float32)
        if sr != 16000:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        t0 = time.time()
        hyp = transcribe(wav, model, tok, fe)
        dt = time.time() - t0
        timings.append(dt)
        pairs.append({"ref": ref, "hyp": hyp, "wall_s": round(dt, 2)})
        print(f"[interfaze] {i+1}/{len(matched)}  {dt:.1f}s  ref={ref[:50]!r}  hyp={hyp[:50]!r}",
              flush=True)

    wer = corpus_wer([(p["ref"], p["hyp"]) for p in pairs], nrm)
    mean_s = sum(timings) / len(timings)
    res = {
        "tag": tag, "n_clips": len(pairs), "norm_corpus_wer": round(wer, 2),
        "mean_s_per_clip": round(mean_s, 2), "total_decode_s": round(sum(timings), 1),
        "gpu": _GPU, "gpu_rate_usd_per_hr": 2.50,
        "extrapolated_full_2620_decode_cost_usd": round(mean_s * 2620 * (2.50 / 3600), 2),
        "note": "extrapolation ignores model-load time (one-time, ~load_s) and any batching "
               "gains from running the full set in one session",
    }
    print(json.dumps(res, indent=2), flush=True)
    with open(f"/data/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(f"/data/{tag}_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    vol.commit()
    return res


@app.local_entrypoint()
def cost_pilot(n: int = 20, tag: str = "", split: str = "testclean"):
    """Cheap timing pilot before committing to the full 2,620-clip run.

    Fresh tag per size on purpose -- a hardcoded tag would let a full run silently overwrite
    the pilot's result file, destroying the record of the earlier measurement."""
    tag = tag or (f"interfaze_pilot_n{n}" if n < 2620 else "interfaze_full")
    r = run.remote(n=n, tag=tag, split=split)
    print(f"\nPilot WER (n={r['n_clips']}, NOT comparable to full-set numbers): "
          f"{r['norm_corpus_wer']}%")
    print(f"Mean seconds/clip: {r['mean_s_per_clip']}")
    print(f"Extrapolated cost for the full 2,620-clip test-clean run: "
          f"${r['extrapolated_full_2620_decode_cost_usd']} (decode only, excludes one-time "
          f"model load)")
