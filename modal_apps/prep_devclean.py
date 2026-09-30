"""prep_devclean.py — a PROPERLY DISJOINT validation set, with the disjointness VERIFIED.

WHY THIS EXISTS. Checkpoint selection has been running on a dev split whose 178 speakers are
ALL present in training (measured: dev_overlap.json, 178/178). That is the exact mechanism
that broke the 100h chain -- its epoch 16 scored BETTER on that dev and WORSE on test than
epoch 11. A dev set that shares speakers with train cannot see speaker overfitting, which is
the failure mode that matters.

WHY NOT test-clean: selecting on the set we report is fitting the test set. Strictly worse.

WHY NOT a hand-made split: a previous attempt in this project built a SIX-speaker dev and it
ANTI-TRACKED test-clean. Too few speakers means selection chases those voices' idiosyncrasies.
That mistake is the reason this file verifies rather than assumes.

WHAT THIS USES: LibriSpeech dev-clean -- the corpus's own validation split, speaker-disjoint
from both train and test BY CORPUS DESIGN (Panayotov et al., ICASSP 2015). It is the set the
field uses precisely to avoid inventing one.

WHAT IS VERIFIED HERE, rather than asserted:
  1. the number of DISTINCT SPEAKERS in dev-clean (expected ~40; if it comes back small,
     that is the 6-speaker failure repeating and the run should be abandoned);
  2. per-speaker clip counts, so we can see it is not dominated by one voice;
  3. ZERO speaker overlap with test-clean, checked by streaming test-clean's ids.
Train-side disjointness is a documented property of the corpus splits; our cached train shards
store only an enumeration index, not LibriSpeech speaker ids, so it cannot be re-derived here.
That limitation is stated rather than papered over -- and the dual-track selection safeguard
(record what BOTH devs would have chosen) is what actually protects the run.

LibriSpeech utterance ids are "SPEAKER-CHAPTER-UTTERANCE", so the speaker is the id prefix.

Run:  modal run modal_apps/prep_devclean.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-prepdev")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

MIN_SPEAKERS = 25          # abort threshold: below this we are back in 6-speaker territory


def _spk(uid):
    """LibriSpeech id 'SPEAKER-CHAPTER-UTTERANCE' -> speaker."""
    return str(uid).split("-")[0]


@app.function(image=qwen_image, gpu="T4", timeout=4*3600, volumes={"/data": vol}, retries=3)
def prep():
    import io, os, json, torch, collections, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_asr import Qwen3ASRModel
    from qwen_sdar.encoder import QWEN_REPO, QWEN_REVISION, _find_torch_module, ENCODER_MODULE

    # ---- 1. speaker audit of dev-clean, BEFORE spending on feature extraction ----
    ds = load_dataset("librispeech_asr", "clean", split="validation", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows = list(ds)
    spk = collections.Counter(_spk(r["id"]) for r in rows)
    print(f"[dev] dev-clean: {len(rows)} clips, {len(spk)} distinct speakers", flush=True)
    top = spk.most_common(3)
    print(f"[dev] clips per speaker: min {min(spk.values())} median "
          f"{sorted(spk.values())[len(spk)//2]} max {max(spk.values())} | top3 {top}", flush=True)
    assert len(spk) >= MIN_SPEAKERS, (
        f"dev-clean reports only {len(spk)} speakers (<{MIN_SPEAKERS}). That is the "
        f"6-speaker failure regime -- ABORTING rather than selecting on it.")

    # ---- 2. VERIFY zero speaker overlap with test-clean ----
    tds = load_dataset("librispeech_asr", "clean", split="test", streaming=True)
    tds = tds.cast_column("audio", Audio(decode=False))
    tspk = {_spk(r["id"]) for r in tds}
    overlap = set(spk) & tspk
    print(f"[dev] test-clean speakers: {len(tspk)} | OVERLAP with dev-clean: {len(overlap)}",
          flush=True)
    assert not overlap, f"dev-clean shares speakers with test-clean: {sorted(overlap)[:10]}"
    print("[dev] VERIFIED: dev-clean is speaker-disjoint from test-clean", flush=True)

    # ---- 3. features, via the SAME fast hook path as prep_features.py ----
    out_path = "/data/dev_clean_feats.pt"
    if os.path.exists(out_path):
        print(f"[dev] {out_path} exists ({len(torch.load(out_path, weights_only=False))} clips)",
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
                print(f"[dev] {i+1}/{len(rows)}", flush=True)
                torch.save(items, out_path); vol.commit()
        torch.save(items, out_path); vol.commit()
        print(f"[dev] DONE: {len(items)} clips -> {out_path}", flush=True)

    res = {"n_clips": len(rows), "n_speakers": len(spk),
           "clips_per_speaker_min": min(spk.values()),
           "clips_per_speaker_max": max(spk.values()),
           "test_clean_speakers": len(tspk), "speaker_overlap_with_test": len(overlap),
           "note": "train-side disjointness is a documented LibriSpeech split property; our "
                   "cached train shards store an enumeration index, not speaker ids, so it "
                   "cannot be re-derived here."}
    with open("/data/dev_clean_audit.json", "w") as fp:
        json.dump(res, fp, indent=2)
    vol.commit()
    print("\nDEVCLEAN_AUDIT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(prep.remote(), indent=2))
