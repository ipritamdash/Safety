"""step0_checks.py — roadmap step-0 data checks, run before the 100h phase.

Check A (GPU): the encoder feature hook keeps only the first `audio_tower` call per
transcribe(). Count calls on the longest clips we can find; more than one call per
clip means long audio would be silently truncated.

Check B (CPU): the CTC loss requires more audio frames (after 2x downsampling) than
transcript tokens. Estimate the failure rate over a sample of train-clean-100 so loss
coverage in the main run is a known number.

Run:  modal run --detach modal_apps/exploratory/step0_checks.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "datasets", "soundfile", "librosa", "numpy", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets", "soundfile", "transformers==4.52.3", "huggingface_hub", "numpy")
)
app = modal.App("qwen-sdar-step0")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=qwen_image, gpu="T4", timeout=1800)
def hook_call_check(n_scan: int = 300, n_test: int = 5):
    """Find the longest clips in the first n_scan and count audio_tower calls on each."""
    import io, torch, soundfile as sf
    from datasets import load_dataset, Audio
    from qwen_sdar.encoder import load_qwen, _find_torch_module, ENCODER_MODULE

    ds = load_dataset("librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips = []
    for i, s in enumerate(ds):
        if i >= n_scan:
            break
        b = s["audio"]["bytes"]
        info = sf.info(io.BytesIO(b))
        clips.append((info.duration, b))
    clips.sort(key=lambda x: -x[0])
    longest = clips[:n_test]

    qm = load_qwen()
    core = _find_torch_module(qm)
    enc = dict(core.named_modules())[ENCODER_MODULE]
    results = []
    for dur, b in longest:
        calls = [0]
        h = enc.register_forward_hook(lambda m, i, o: calls.__setitem__(0, calls[0] + 1))
        arr, sr = sf.read(io.BytesIO(b))
        qm.transcribe(audio=(arr, sr))
        h.remove()
        results.append({"duration_s": round(dur, 1), "audio_tower_calls": calls[0]})
    ok = all(r["audio_tower_calls"] == 1 for r in results)
    return {"single_call_ok": ok, "tested": results}


@app.function(image=cpu_image, timeout=3600)
def ctc_length_scan(n_sample: int = 2000):
    """Estimate the fraction of clips where transcript tokens exceed audio frames.

    Frames after the adapter's 2x downsample ~= duration_s * 12.5 (25 Hz encoder).
    Uses the SDAR tokenizer for token counts.
    """
    import io, soundfile as sf
    from datasets import load_dataset, Audio
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    SDAR_REPO = "JetLM/SDAR-1.7B-Chat-b32"      # tokenizer only; same across variants
    SDAR_REVISION = "2c83c05d84be90a01c72443b2123ebf0376f6fd4"

    tok_path = snapshot_download(SDAR_REPO, revision=SDAR_REVISION,
                                 allow_patterns=["*.json", "*.txt", "tokenization*", "*.jinja"])
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)

    ds = load_dataset("librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    total, fail, margins = 0, 0, []
    for i, s in enumerate(ds):
        if i >= n_sample:
            break
        dur = sf.info(io.BytesIO(s["audio"]["bytes"])).duration
        frames = int(dur * 12.5)
        tokens = len(tok(s["text"].lower(), add_special_tokens=False).input_ids)
        total += 1
        if frames < tokens:
            fail += 1
        margins.append(frames - tokens)
    margins.sort()
    return {"sampled": total, "ctc_infeasible": fail,
            "rate_pct": round(100 * fail / max(1, total), 2),
            "min_margin": margins[0], "p5_margin": margins[len(margins) // 20]}


@app.local_entrypoint()
def main():
    a = hook_call_check.remote()
    print("\n=== A) encoder hook single-call check ===")
    print("single_call_ok:", a["single_call_ok"])
    for r in a["tested"]:
        print(f"  {r['duration_s']}s -> {r['audio_tower_calls']} call(s)")
    b = ctc_length_scan.remote()
    print("\n=== B) CTC length-constraint scan ===")
    print(f"sample {b['sampled']} clips | infeasible {b['ctc_infeasible']} ({b['rate_pct']}%)")
    print(f"min frame-token margin {b['min_margin']} | 5th percentile {b['p5_margin']}")
