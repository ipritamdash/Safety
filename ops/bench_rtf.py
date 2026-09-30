"""bench_rtf.py — cross-system RTF + WER benchmark, canonical protocol.

One box (A100), one protocol, every system measured identically:

  RTF        = processing_seconds / audio_seconds       (classical; lower = faster;
               1.0 = takes exactly as long as the audio lasts)
  RTFx       = 1 / RTF                                  (reported for reference)
  audio_seconds: true waveform samples / sample_rate (never frame proxies)
  timed span: EVERYTHING from raw waveform to final text — feature extraction,
              model forward, decoding, detokenization. Model load excluded.
  warmup:    first 10 clips run and discarded from timing (kept for WER).
  mode:      single-stream (batch 1, sequential) — the primary number.
  WER:       whisper EnglishTextNormalizer both sides + jiwer, full test-clean.

Usage (per system, inside that system's own venv):
  python3 bench_rtf.py --system whisper_large_v3 --audio /home/audio/LibriSpeech/test-clean \
      --out /home/bench/results/whisper_large_v3.json [--limit 0]

Each system adapter implements transcribe(wav_float32_16k) -> text and is timed
around exactly that call. Systems live in _SYSTEMS below; unavailable deps fail
loudly at load, never silently skip.
"""
import argparse
import glob
import json
import os
import time


def iter_clips(root):
    """Yield (utt_id, flac_path, ref_text) for the full split, sorted by id."""
    for trans in sorted(glob.glob(os.path.join(root, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(trans)
        for line in open(trans):
            uid, ref = line.strip().split(" ", 1)
            yield uid, os.path.join(d, uid + ".flac"), ref.lower()


def load_wav(path):
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32")
    assert sr == 16000, (path, sr)
    return wav, len(wav) / sr


# --------------------------------------------------------------- system adapters
def sys_whisper_large_v3(device):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    mid = "openai/whisper-large-v3"
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        mid, torch_dtype=torch.float16).to(device).eval()

    def transcribe(wav):
        with torch.no_grad():
            feats = proc(wav, sampling_rate=16000,
                         return_tensors="pt").input_features.half().to(device)
            ids = model.generate(feats, language="en", task="transcribe")
            return proc.batch_decode(ids, skip_special_tokens=True)[0]
    return transcribe


def sys_distil_whisper(device):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    mid = "distil-whisper/distil-large-v3.5"
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        mid, torch_dtype=torch.float16).to(device).eval()

    def transcribe(wav):
        with torch.no_grad():
            feats = proc(wav, sampling_rate=16000,
                         return_tensors="pt").input_features.half().to(device)
            ids = model.generate(feats, language="en", task="transcribe")
            return proc.batch_decode(ids, skip_special_tokens=True)[0]
    return transcribe


def sys_faster_whisper(device):
    from faster_whisper import WhisperModel
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    def transcribe(wav):
        segs, _ = model.transcribe(wav, language="en", beam_size=1)
        return " ".join(s.text for s in segs)
    return transcribe


def sys_parakeet(device):
    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.from_pretrained(
        "nvidia/parakeet-tdt-0.6b-v2").eval().cuda()

    def transcribe(wav):
        out = model.transcribe([wav], verbose=False)
        h = out[0]
        return h.text if hasattr(h, "text") else str(h)
    return transcribe


def sys_qwen3_asr(device):
    # exact id/recipe filled from the research report before running; fail loud.
    from qwen_asr import Qwen3ASRModel                      # noqa: F401
    model = Qwen3ASRModel.from_pretrained(
        os.environ.get("QWEN_ASR_ID", "Qwen/Qwen3-ASR-1.7B")).eval().cuda()

    def transcribe(wav):
        return model.transcribe(wav, sampling_rate=16000)
    return transcribe


_SYSTEMS = {
    "whisper_large_v3": sys_whisper_large_v3,
    "distil_whisper": sys_distil_whisper,
    "faster_whisper": sys_faster_whisper,
    "parakeet_tdt_0.6b_v2": sys_parakeet,
    "qwen3_asr": sys_qwen3_asr,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=sorted(_SYSTEMS))
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = full split")
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    import torch
    dev = "cuda"
    transcribe = _SYSTEMS[a.system](dev)
    clips = list(iter_clips(a.audio))
    assert len(clips) == 2620 or a.limit, f"expected full test-clean, got {len(clips)}"
    if a.limit:
        clips = clips[:a.limit]
    pairs, t_proc, t_audio, timed_n = [], 0.0, 0.0, 0
    for i, (uid, path, ref) in enumerate(clips):
        wav, dur = load_wav(path)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hyp = transcribe(wav)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= a.warmup:
            t_proc += dt
            t_audio += dur
            timed_n += 1
        pairs.append((ref, hyp))
        if (i + 1) % 250 == 0:
            print(f"[{a.system}] {i + 1}/{len(clips)}  running RTF "
                  f"{t_proc / max(t_audio, 1e-9):.4f}", flush=True)
    from whisper_normalizer.english import EnglishTextNormalizer
    import jiwer
    nrm = EnglishTextNormalizer()
    e = n = 0
    for ref, hyp in pairs:
        o = jiwer.process_words([nrm(ref)], [nrm(hyp)])
        e += o.substitutions + o.deletions + o.insertions
        n += o.hits + o.substitutions + o.deletions
    rtf = t_proc / t_audio
    res = dict(system=a.system, n_clips=len(pairs), timed_clips=timed_n,
               wer=round(100 * e / n, 3), errors=e, ref_words=n,
               rtf=round(rtf, 5), rtfx=round(1 / rtf, 1),
               proc_seconds=round(t_proc, 1), audio_seconds=round(t_audio, 1),
               gpu=torch.cuda.get_device_name(0),
               protocol="single-stream b1, wav-true durations, featurization "
                        "inside timed span, model load excluded, 10-clip warmup")
    print(json.dumps(res, indent=2), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
