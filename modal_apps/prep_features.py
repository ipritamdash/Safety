"""prep_features.py — build-spec step 2: encoder features for LibriSpeech-100h, cached once.

Extracts Qwen3-ASR-0.6B encoder features for all of train-clean-100 (~28.5k clips),
sharded across parallel T4 workers, cached to the volume in fp16 shards.

Speed: uses the same hook path as always (identical preprocessing by construction) but
with max_new_tokens=1, so the expensive transcription generation is skipped — the
encoder and prefill run, one token decodes, the hook captures the features.

Dev split: a seeded random sample of clip indices is held out and saved separately.

Verification gate (runs first): for a few clips, features captured the fast way are
compared against the original full-transcription hook path — frame counts must match
exactly, cosine similarity > 0.999 — and the fp16 round-trip is checked.

Run:  modal run --detach modal_apps/prep_features.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-prep100h")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

N_SHARDS = 4
DEV_SEED = 7
DEV_SIZE = 300


def _fast_qwen():
    """Load Qwen3-ASR configured so transcribe() generates only one token."""
    import torch
    from qwen_asr import Qwen3ASRModel
    from qwen_sdar.encoder import QWEN_REPO, QWEN_REVISION
    return Qwen3ASRModel.from_pretrained(
        QWEN_REPO, revision=QWEN_REVISION, dtype=torch.bfloat16,
        device_map="cuda:0", max_new_tokens=1,
    )


@app.function(image=qwen_image, gpu="T4", timeout=1200)
def verify_gate():
    """Fast-path features must match the original path; fp16 round-trip must be tight."""
    import io, torch, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_sdar.encoder import load_qwen, extract_features, _find_torch_module, ENCODER_MODULE

    ds = load_dataset("librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips = []
    for i, s in enumerate(ds):
        if i >= 5:
            break
        clips.append(sf.read(io.BytesIO(s["audio"]["bytes"])))

    slow = load_qwen()                       # original: full transcription
    slow_feats = [extract_features(slow, c) for c in clips]
    del slow
    torch.cuda.empty_cache()

    fast = _fast_qwen()                      # fast: one-token generation
    core = _find_torch_module(fast)
    enc = dict(core.named_modules())[ENCODER_MODULE]
    fast_feats = []
    for c in clips:
        cap = {}
        h = enc.register_forward_hook(lambda m, i, o: cap.setdefault("o", o))
        fast.transcribe(audio=c)
        h.remove()
        o = cap["o"]
        f = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
        fast_feats.append(f.squeeze(0).float().cpu())

    report = []
    for a, b in zip(slow_feats, fast_feats):
        frames_equal = a.shape == b.shape
        cos = torch.nn.functional.cosine_similarity(
            a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item() if frames_equal else 0.0
        b16 = b.to(torch.float16).float()    # fp16 round-trip
        cos16 = torch.nn.functional.cosine_similarity(
            b.flatten().unsqueeze(0), b16.flatten().unsqueeze(0)).item()
        report.append({"frames_equal": frames_equal, "cos_fast_vs_slow": round(cos, 6),
                       "cos_fp16_roundtrip": round(cos16, 6)})
    ok = all(r["frames_equal"] and r["cos_fast_vs_slow"] > 0.999
             and r["cos_fp16_roundtrip"] > 0.999 for r in report)
    return {"pass": ok, "clips": report}


@app.function(image=qwen_image, gpu="T4", timeout=4 * 3600, volumes={"/data": vol})
def prep_shard(shard: int):
    import io, random, torch, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_sdar.encoder import _find_torch_module, ENCODER_MODULE

    qm = _fast_qwen()
    core = _find_torch_module(qm)
    enc = dict(core.named_modules())[ENCODER_MODULE]

    ds = load_dataset("librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    items, done = [], 0
    for i, s in enumerate(ds):
        if i % N_SHARDS != shard:
            continue
        arr, sr = sf.read(io.BytesIO(s["audio"]["bytes"]))
        cap = {}
        h = enc.register_forward_hook(lambda m, i_, o: cap.setdefault("o", o))
        qm.transcribe(audio=(arr, sr))
        h.remove()
        o = cap["o"]
        f = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
        items.append({"idx": i, "features": f.squeeze(0).to(torch.float16).cpu(),
                      "text": s["text"].lower()})
        done += 1
        if done % 500 == 0:
            print(f"shard {shard}: {done} clips", flush=True)
            torch.save(items, f"/data/feats100h_shard{shard}.pt")
            vol.commit()
    torch.save(items, f"/data/feats100h_shard{shard}.pt")
    vol.commit()
    print(f"shard {shard} DONE: {done} clips", flush=True)
    return done


@app.function(image=qwen_image, timeout=600, volumes={"/data": vol})
def write_dev_split():
    import json, random
    rng = random.Random(DEV_SEED)
    # train-clean-100 has 28539 clips; hold out DEV_SIZE indices
    dev = sorted(rng.sample(range(28539), DEV_SIZE))
    with open("/data/dev_split_100h.json", "w") as fp:
        json.dump({"seed": DEV_SEED, "dev_indices": dev}, fp)
    vol.commit()
    return len(dev)


@app.local_entrypoint()
def main():
    g = verify_gate.remote()
    print("=== verification gate ===")
    for r in g["clips"]:
        print(" ", r)
    if not g["pass"]:
        print("GATE FAILED — not launching shards.")
        return
    print("gate PASSED — launching shards + dev split")
    n_dev = write_dev_split.remote()
    print(f"dev split: {n_dev} clips held out")
    counts = list(prep_shard.map(range(N_SHARDS)))
    print("shard counts:", counts, "| total:", sum(counts))
