"""fleurs_to_librispeech_layout.py -- materialise FLEURS en_us test as LibriSpeech-shaped audio.

WHY. Both canonical runners (`bench_rtf.py` for the open baselines, `bench_api.py` for the
hosted services) discover clips by globbing `<root>/*/*/*.trans.txt` and reading the sibling
`.flac`. Rather than teach either script a second corpus format -- which would mean the
FLEURS rows and the LibriSpeech rows no longer share a code path, and any divergence would be
invisible -- we write FLEURS into the layout they already expect. The scripts stay byte-identical
to the ones that produced the published test-clean numbers.

WHAT IS PRESERVED. FLEURS ships 16 kHz audio, which is what `bench_rtf.load_wav` asserts; we
re-verify per clip rather than trusting the corpus. Transcripts are written verbatim from the
`transcription` field, the same field `full_decode.EVAL_SETS` uses for FLEURS feature
extraction, so the audio path and the feature path score against identical references.

WHAT IS SYNTHETIC. FLEURS has no speaker/chapter hierarchy, so the two directory levels are
filled with a fixed bucket and the clip index. Nothing downstream reads them as identifiers:
both runners use them only to locate files, and the utterance id is what appears in results.

Usage:
  python3 ops/fleurs_to_librispeech_layout.py --out artifacts/fleurs_audio/FLEURS/test
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-n", type=int, default=647,
                    help="FLEURS en_us test size; full_decode.N_FLEURS_EN records 647")
    a = ap.parse_args()

    import soundfile as sf
    from datasets import load_dataset, Audio

    # streaming=True mirrors full_decode.extract_testclean: a non-streaming load pulls every
    # split's archives (train/dev/test) even when only test is requested, which is several GB
    # for a 647-clip evaluation.
    ds = load_dataset("google/fleurs", "en_us", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=True, sampling_rate=16000))

    os.makedirs(a.out, exist_ok=True)
    # 100 clips per "chapter" keeps directories small enough to list quickly while leaving the
    # glob depth identical to LibriSpeech.
    written, trans = 0, {}
    for i, s in enumerate(ds):
        spk = f"F{i // 1000:03d}"
        chap = f"{i // 100:04d}"
        d = os.path.join(a.out, spk, chap)
        os.makedirs(d, exist_ok=True)
        uid = f"{spk}-{chap}-{i:04d}"
        wav = s["audio"]["array"]
        sr = s["audio"]["sampling_rate"]
        assert sr == 16000, f"{uid}: expected 16 kHz, got {sr}"
        sf.write(os.path.join(d, uid + ".flac"), wav, sr, format="FLAC")
        trans.setdefault((spk, chap), []).append((uid, s["transcription"]))
        written += 1

    for (spk, chap), rows in trans.items():
        p = os.path.join(a.out, spk, chap, f"{spk}-{chap}.trans.txt")
        with open(p, "w") as f:
            for uid, text in rows:
                # LibriSpeech transcripts are upper-case and unpunctuated; the scorer's
                # normalizer folds case on both sides, so we write the text unchanged and let
                # the same normalizer that scores LibriSpeech handle it.
                f.write(f"{uid} {text}\n")

    assert written == a.expect_n, f"wrote {written} clips, expected {a.expect_n}"
    print(f"[fleurs] wrote {written} clips under {a.out}")
    print(f"[fleurs] {len(trans)} transcript files")


if __name__ == "__main__":
    main()
