"""prep_testother.py — encoder features for LibriSpeech test-other, gated like prep_devclean.

WHY THIS EXISTS. Every external system in the benchmark reports test-clean AND
test-other; this project has only ever decoded test-clean. One featurization of
test-other closes that gap. Derived from prep_devclean.py (the file that built
dev_clean_feats.pt) with the dataset config/split changed and the audit adapted; the
hook path, dtype, save schema, and checkpointing are byte-for-byte the same so the
resulting file is drop-in compatible with decode_p400_box.py --feats.

GATES (run before/during extraction, abort on failure):
  1. clip count must be exactly 2,939 (the published size of test-other);
  2. speaker audit — distinct-speaker count printed and must be >= 25 (the 6-speaker
     failure regime guard, same threshold as prep_devclean);
  3. save schema identical to dev/test-clean feats: {idx, features fp16, text, spk}.

Run:  python3 ops/launch.py modal_apps/prep_testother.py   (detached, per project rule)
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy",
                 "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-preptestother")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

EXPECTED_CLIPS = 2939
MIN_SPEAKERS = 25


def _spk(uid):
    """LibriSpeech id 'SPEAKER-CHAPTER-UTTERANCE' -> speaker."""
    return str(uid).split("-")[0]


@app.function(image=qwen_image, gpu="T4", timeout=4 * 3600, volumes={"/data": vol},
              retries=3)
def prep():
    import collections
    import io
    import json
    import os

    import soundfile as sf
    import torch
    from datasets import Audio, load_dataset
    from qwen_asr import Qwen3ASRModel
    from qwen_sdar.encoder import (ENCODER_MODULE, QWEN_REPO, QWEN_REVISION,
                                   _find_torch_module)

    # ---- 1. audit BEFORE spending on extraction ----
    ds = load_dataset("librispeech_asr", "other", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows = list(ds)
    spk = collections.Counter(_spk(r["id"]) for r in rows)
    print(f"[t-other] {len(rows)} clips, {len(spk)} distinct speakers", flush=True)
    print(f"[t-other] clips/speaker: min {min(spk.values())} median "
          f"{sorted(spk.values())[len(spk) // 2]} max {max(spk.values())}", flush=True)
    assert len(rows) == EXPECTED_CLIPS, (
        f"test-other should have {EXPECTED_CLIPS} clips, got {len(rows)} — wrong split?")
    assert len(spk) >= MIN_SPEAKERS, (
        f"only {len(spk)} speakers (<{MIN_SPEAKERS}) — refusing to proceed")

    # ---- 2. features via the SAME fast hook path as dev/test-clean ----
    out_path = "/data/test_other_feats.pt"
    if os.path.exists(out_path):
        print(f"[t-other] {out_path} exists "
              f"({len(torch.load(out_path, weights_only=False))} clips) — skipping",
              flush=True)
    else:
        qm = Qwen3ASRModel.from_pretrained(QWEN_REPO, revision=QWEN_REVISION,
                                           dtype=torch.bfloat16, device_map="cuda:0",
                                           max_new_tokens=1)
        core = _find_torch_module(qm)
        enc = dict(core.named_modules())[ENCODER_MODULE]
        items = []
        for i, s in enumerate(rows):
            arr, sr = sf.read(io.BytesIO(s["audio"]["bytes"]))
            cap = {}
            hh = enc.register_forward_hook(lambda m, i_, o: cap.setdefault("o", o))
            qm.transcribe(audio=(arr, sr))
            hh.remove()
            o = cap["o"]
            f = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
            items.append({"idx": i, "features": f.squeeze(0).to(torch.float16).cpu(),
                          "text": s["text"].lower(), "spk": _spk(s["id"])})
            if (i + 1) % 250 == 0:
                print(f"[t-other] {i + 1}/{len(rows)}", flush=True)
                torch.save(items, out_path)
                vol.commit()
        torch.save(items, out_path)
        vol.commit()
        print(f"[t-other] DONE: {len(items)} clips -> {out_path}", flush=True)

    audit = {"n_clips": len(rows), "n_speakers": len(spk),
             "clips_per_speaker_min": min(spk.values()),
             "clips_per_speaker_max": max(spk.values())}
    with open("/data/test_other_audit.json", "w") as fp:
        json.dump(audit, fp, indent=2)
    vol.commit()
    return audit


@app.local_entrypoint()
def main():
    print(prep.remote())
