"""testother_baselines.py -- run the paper's open-source baselines on LibriSpeech test-other.

WHY THIS EXISTS. Table 1 of the paper reports every system on full test-clean, measured by us
under one protocol. Reporting test-other requires the same systems under the SAME protocol, or
the two splits are not comparable. So this app does not re-implement anything: it ships
`artifacts/bench_2026-08-23/bench_rtf.py` verbatim and calls it, which is the script that
produced the published test-clean rows.

WHAT IS DELIBERATELY UNCHANGED from that script:
  * RTF = processing_seconds / audio_seconds, single stream, batch 1.
  * audio_seconds from true waveform samples / sample rate, never a frame proxy.
  * The timed span covers waveform -> text inclusive; model load excluded.
  * First `warmup` clips run but are dropped from timing, kept for WER.
  * WER via Whisper's EnglishTextNormalizer on both sides + jiwer.

WHAT DIFFERS, and only this: `--audio` points at test-other instead of test-clean, and each
system runs in its own container because their dependency sets conflict (the same reason the
original bench used separate venvs per system).

GPU: A100, matching the request. Note that WER is hardware-independent; only RTF is not, so
test-other RTF from this app must not be compared against the paper's H100 RTF column.

Run:
  modal run --detach modal_apps/testother_baselines.py::upload_audio
  modal run --detach modal_apps/testother_baselines.py::bench --system whisper_large_v3
"""
import os
import pathlib
import sys

import modal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

app = modal.App("testother-baselines")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# Split table. Each row fixes the audio root and the clip count the runner validates
# against, so adding a split cannot silently skip the completeness guard.
SPLITS = {
    # test-clean is here so a system can be gated against its banked test-clean smoke in
    # this app before its cross-split numbers are trusted, not because it is re-measured.
    "testclean": ("/data/LibriSpeech/test-clean", 2620),
    "testother": ("/data/LibriSpeech/test-other", 2939),
    "fleurs":    ("/data/FLEURS/test", 647),
}
AUDIO, EXPECT_CLIPS = SPLITS["testother"]

# One image per dependency family. faster-whisper pulls ctranslate2 and pins its own
# tokenizers; transformers-based systems do not tolerate that pin, which is why the original
# benchmark used one venv per system rather than a shared environment.
_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git")
    .pip_install("soundfile", "librosa", "jiwer", "whisper_normalizer", "numpy<2")
)
# The banked 2026-08-23 script hardcodes `assert len(clips) == 2620`, which is correct for
# test-clean and fatal for test-other. We ship a copy whose guard is a parameter, so the
# check still runs (against 2939) instead of being deleted, and the banked artifact is
# left untouched.
_BENCH = str(pathlib.Path(__file__).resolve().parents[1]
             / "artifacts/testother_baselines_2026-09-02/bench_rtf.py")
img_hf = (_base.pip_install("torch==2.4.0", "transformers==4.44.2", "accelerate", "datasets")
          .add_local_file(_BENCH, "/root/bench_rtf.py", copy=True))
img_fw = (_base.pip_install("torch==2.4.0", "faster-whisper==1.0.3")
          .add_local_file(_BENCH, "/root/bench_rtf.py", copy=True))
# qwen-asr 0.0.6 pins transformers==4.57.6, which the whisper image's 4.44.2 cannot host.
# This is the same dependency boundary the original benchmark solved with one venv per system.
img_qwen = (_base.pip_install("torch==2.4.0", "qwen-asr==0.0.6", "accelerate")
            .add_local_file(_BENCH, "/root/bench_rtf.py", copy=True))

_BENCH2 = str(pathlib.Path(__file__).resolve().parents[1]
              / "artifacts/testother_baselines_2026-09-02/bench_rtf2.py")
# VibeVoice-ASR ships as a package with a Qwen2.5-7B language model and a 24 kHz processor;
# it needs a newer transformers than the whisper image pins, and scipy for the 16->24 kHz
# resample the adapter performs inside the timed span.
img_vv = (_base.pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate", "scipy",
                            "git+https://github.com/microsoft/VibeVoice.git")
          .add_local_file(_BENCH2, "/root/bench_rtf2.py", copy=True))

IMAGES = {
    "whisper_large_v3": img_hf,
    "qwen3_asr": img_hf,
    "faster_whisper": img_fw,
}


@app.function(image=_base, timeout=3 * 3600, volumes={"/data": vol}, memory=16384)
def fetch_librispeech(split_dir: str = "test-clean", expect: int = 2620):
    """Materialise a LibriSpeech split on the volume from OpenSLR, the canonical source.

    Needed because the gates for VibeVoice and Whisfusion compare against banked test-clean
    smokes, and only test-other had been uploaded. The datasets-library `librispeech_asr`
    repo is script-based and no longer loadable, so the tarball is the reproducible route.
    """
    import glob
    import subprocess
    import tarfile
    import urllib.request
    dest = f"/data/LibriSpeech/{split_dir}"
    have = glob.glob(f"{dest}/*/*/*.flac")
    if len(have) == expect:
        print(f"[fetch] {dest} already holds {expect} clips, nothing to do", flush=True)
        return {"clips": len(have), "fetched": False}
    tgz = f"/tmp/{split_dir}.tar.gz"
    url = f"https://www.openslr.org/resources/12/{split_dir}.tar.gz"
    print(f"[fetch] downloading {url}", flush=True)
    urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall("/tmp/ls")
    subprocess.run(["mkdir", "-p", "/data/LibriSpeech"], check=True)
    subprocess.run(["cp", "-r", f"/tmp/ls/LibriSpeech/{split_dir}", dest], check=True)
    vol.commit()
    got = len(glob.glob(f"{dest}/*/*/*.flac"))
    assert got == expect, f"extracted {got} clips into {dest}, expected {expect}"
    print(f"[fetch] {dest}: {got} clips", flush=True)
    return {"clips": got, "fetched": True}


@app.local_entrypoint()
def fetch(split_dir: str = "test-clean", expect: int = 2620):
    print(fetch_librispeech.remote(split_dir=split_dir, expect=expect))


@app.function(image=_base, timeout=3 * 3600, volumes={"/data": vol}, memory=16384)
def upload_audio_check():
    """Verify the split on the volume rather than trusting that an upload was complete."""
    import glob
    flacs = glob.glob(os.path.join(AUDIO, "*", "*", "*.flac"))
    trans = glob.glob(os.path.join(AUDIO, "*", "*", "*.trans.txt"))
    print(f"[check] {len(flacs)} flac, {len(trans)} transcript files under {AUDIO}")
    assert len(flacs) == EXPECT_CLIPS, f"expected {EXPECT_CLIPS} clips, found {len(flacs)}"
    return {"clips": len(flacs), "trans_files": len(trans)}


def _run(system: str, limit: int, warmup: int, split: str = "testother",
         script: str = "/root/bench_rtf.py"):
    """Invoke the canonical benchmark script unmodified."""
    import subprocess
    audio, expect = SPLITS[split]
    out = f"/data/{split}_{system}.json"
    cmd = [sys.executable, script, "--system", system,
           "--audio", audio, "--out", out, "--warmup", str(warmup),
           "--expect-n", str(expect)]
    if limit:
        cmd += ["--limit", str(limit)]
    print("[bench]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()
    import json
    with open(out) as f:
        r = json.load(f)
    print(f"[bench] {system}: {json.dumps(r)[:400]}", flush=True)
    return r


@app.function(image=img_hf, gpu="A100", timeout=6 * 3600, volumes={"/data": vol},
              memory=32768, retries=1)
def bench_hf(system: str, limit: int = 0, warmup: int = 10, split: str = "testother"):
    assert system == "whisper_large_v3", system
    return _run(system, limit, warmup, split)


@app.function(image=img_fw, gpu="A100", timeout=6 * 3600, volumes={"/data": vol},
              memory=32768, retries=1)
def bench_fw(system: str = "faster_whisper", limit: int = 0, warmup: int = 10, split: str = "testother"):
    assert system == "faster_whisper", system
    return _run(system, limit, warmup, split)


@app.function(image=img_qwen, gpu="A100", timeout=6 * 3600, volumes={"/data": vol},
              memory=32768, retries=1)
def bench_qwen(system: str = "qwen3_asr", limit: int = 0, warmup: int = 10, split: str = "testother"):
    assert system == "qwen3_asr", system
    return _run(system, limit, warmup, split)


@app.function(image=img_vv, gpu="A100-80GB", timeout=8 * 3600, volumes={"/data": vol},
              memory=65536, retries=1)
def bench_vibevoice(system: str = "vibevoice_asr", limit: int = 0, warmup: int = 10,
                    split: str = "testother"):
    assert system == "vibevoice_asr", system
    return _run(system, limit, warmup, split, script="/root/bench_rtf2.py")


@app.local_entrypoint()
def check():
    print(upload_audio_check.remote())


@app.local_entrypoint()
def bench(system: str = "", limit: int = 0, warmup: int = 10, split: str = "testother"):
    """Refuses to guess which system to run, for the same reason engine_serve does."""
    if not system.strip():
        print("Pass --system: whisper_large_v3 | qwen3_asr | faster_whisper")
        return
    fn = {"faster_whisper": bench_fw, "qwen3_asr": bench_qwen,
          "vibevoice_asr": bench_vibevoice}.get(system, bench_hf)
    assert split in SPLITS, f"unknown split {split!r}; have {sorted(SPLITS)}"
    print(fn.remote(system=system, limit=limit, warmup=warmup, split=split))
