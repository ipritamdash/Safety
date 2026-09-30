"""whisfusion_crosssplit.py -- Whisfusion on test-other and FLEURS, same protocol as test-clean.

WHY A SEPARATE APP. Whisfusion is the only system in Table 1 whose environment cannot be
expressed as a pip line. It needs three CUDA kernel extensions built from the FlashAttention
source tree (rotary, layer_norm, xentropy), which means a CUDA devel base image with nvcc,
not the runtime image the other baselines use. Putting that in the shared baselines app would
force every other system to rebuild against it.

The build follows the Whisfusion repository's own README verbatim -- torch 2.4.1+cu121 and
FlashAttention v2.6.3 -- rather than the improvised torch 2.13 rebuild the earlier H100 run
had to perform. Following the upstream recipe is the more faithful environment, and the WER
gate below is what decides whether that is true in practice rather than in principle.

GATE. Before either split runs, the first 15 clips of test-clean are decoded and compared
against `artifacts/bench_2026-08-23/smoke_whisfusion.json`, which recorded 17 errors over 283
words on an A100 under this protocol. Whisfusion selects among 15 sampled candidates, so it is
not bit-deterministic; the gate allows +/-3 errors and fails loudly outside that. A silently
mis-built kernel would move it far more than that.

Run:
  modal run --detach modal_apps/whisfusion_crosssplit.py::gate
  modal run --detach modal_apps/whisfusion_crosssplit.py::bench --split testother
"""
import os
import pathlib
import sys

import modal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

app = modal.App("whisfusion-crosssplit")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

REPO = "/opt/Whisfusion"

# Split -> (audio root on the volume, expected clip count). The count is handed to the
# runner as --expect-n so the completeness assertion runs against the right number
# instead of being removed.
SPLITS = {
    "testclean": ("/data/LibriSpeech/test-clean", 2620),
    "testother": ("/data/LibriSpeech/test-other", 2939),
    "fleurs":    ("/data/FLEURS/test", 647),
}

_BENCH = str(pathlib.Path(__file__).resolve().parents[1]
             / "artifacts/whisfusion_crosssplit_2026-09-02/bench_whisfusion.py")

# nvcc is required: the three csrc extensions are compiled, not downloaded as wheels.
img = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "build-essential", "ninja-build", "clang")
    .pip_install(
        "torch==2.4.1", "torchvision==0.19.1", "torchaudio==2.4.1",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install("packaging", "wheel", "setuptools", "ninja", "huggingface_hub",
                 "soundfile", "librosa", "jiwer", "whisper_normalizer", "numpy<2")
    .run_commands(
        # MAX_JOBS bounds the compile's memory; the extensions are large translation units
        # and an unbounded ninja on a build machine ends in an OOM kill rather than an error.
        # The submodule fetch (cutlass) can resolve to an SSH URL, which has no credentials
        # in a build container and fails asking for a GitHub username rather than erroring
        # cleanly. Rewriting SSH forms to HTTPS and disabling the terminal prompt makes the
        # clone deterministic; the retry covers a transient refusal from the ref listing.
        'git config --global url."https://github.com/".insteadOf git@github.com: && '
        'git config --global url."https://github.com/".insteadOf ssh://git@github.com/ && '
        'GIT_TERMINAL_PROMPT=0 git clone --recurse-submodules --branch v2.6.3 '
        'https://github.com/Dao-AILab/flash-attention.git /tmp/fa || '
        '(rm -rf /tmp/fa && sleep 20 && GIT_TERMINAL_PROMPT=0 git clone '
        '--recurse-submodules --branch v2.6.3 '
        'https://github.com/Dao-AILab/flash-attention.git /tmp/fa)',
        "cd /tmp/fa && MAX_JOBS=4 pip install --no-build-isolation .",
        "cd /tmp/fa/csrc/rotary && MAX_JOBS=4 pip install --no-build-isolation .",
        "cd /tmp/fa/csrc/layer_norm && MAX_JOBS=4 pip install --no-build-isolation .",
        "cd /tmp/fa/csrc/xentropy && MAX_JOBS=4 pip install --no-build-isolation .",
        "rm -rf /tmp/fa",
        gpu="A100",  # the extensions probe the compute capability they are built for
    )
    .run_commands(
        f"git clone https://github.com/taeyoun811/Whisfusion.git {REPO}",
        f"cd {REPO} && pip install -r requirements.txt",
        # requirements.txt leaves transformers unpinned at >=4.30.0, so pip resolves it to a
        # 5.x release whose torch backend check rejects torch 2.4.1: the model load then dies
        # claiming PyTorch is not installed when it plainly is. xformers is pinned tightly
        # enough to pull its own torch as well, so torch is reasserted after the fact.
        # tokenizers is pinned alongside transformers: installing transformers with --no-deps
        # avoids disturbing torch but leaves the 5.x tokenizers behind, which 4.44.2 rejects
        # at import as outside its supported range.
        # huggingface_hub is pinned for the same reason: requirements.txt leaves it open at
        # >=0.16.0, pip takes a 1.x release, and transformers 4.44.2 requires <1.0. This one
        # is pinned pre-emptively rather than after a failed build.
        "pip install --no-deps 'transformers==4.44.2' 'tokenizers==0.19.1'",
        "pip install 'huggingface_hub>=0.23.2,<1.0'",
        "pip install 'torch==2.4.1' --index-url https://download.pytorch.org/whl/cu121",
        # Fail the build, not the run: the failure above only surfaced after every kernel had
        # compiled and both checkpoints had downloaded.
        "python -c \"import torch, transformers; "
        "from transformers.utils import is_torch_available; "
        "from transformers import WhisperForConditionalGeneration; "
        "print('torch', torch.__version__, 'transformers', transformers.__version__); "
        "assert is_torch_available(), 'transformers cannot see torch ' + torch.__version__\"",
        # Both checkpoints, the same repo/filename pairs the repository's own download
        # scripts use. Called through the Python API rather than the CLI: current
        # huggingface_hub has retired the `huggingface-cli` entry point in favour of `hf`,
        # so the documented command exits non-zero with a help message.
        "python -c \"from huggingface_hub import hf_hub_download as d; "
        "d(repo_id='nieshen/SMDM', "
        "filename='mdm_safetensors/mdm-170M-100e18-rsl-0.01.safetensors', "
        f"local_dir='{REPO}/pretrained_models')\"",
        "python -c \"from huggingface_hub import hf_hub_download as d; "
        "d(repo_id='taeyoun811/whisfusion', filename='whisfusion_stage2_decoder.pt', "
        f"local_dir='{REPO}/out')\"",
    )
    .env({"WHISFUSION_REPO": REPO})
    .add_local_file(_BENCH, "/root/bench_whisfusion.py", copy=True)
)

# From artifacts/bench_2026-08-23/smoke_whisfusion.json: 17 errors over 283 reference words,
# 15 clips of test-clean, measured on an A100 under this protocol.
GATE_ERRORS, GATE_WORDS, GATE_TOL = 17, 283, 3


def _run(split: str, limit: int, warmup: int, tag: str):
    import json
    import subprocess
    audio, expect = SPLITS[split]
    out = f"/data/{tag}.json"
    cmd = [sys.executable, "/root/bench_whisfusion.py", "--audio", audio, "--out", out,
           "--warmup", str(warmup), "--expect-n", str(expect)]
    if limit:
        cmd += ["--limit", str(limit)]
    print("[whisfusion]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)
    vol.commit()
    with open(out) as f:
        return json.load(f)


@app.function(image=img, gpu="A100", timeout=8 * 3600, volumes={"/data": vol},
              memory=32768, retries=1)
def gate():
    """Decode the banked 15-clip test-clean smoke and compare against the recorded result."""
    r = _run("testclean", limit=15, warmup=10, tag="whisfusion_gate")
    assert r["ref_words"] == GATE_WORDS, (
        f"gate read {r['ref_words']} reference words, expected {GATE_WORDS}; "
        "the clip set differs, so the comparison below would be meaningless")
    delta = r["errors"] - GATE_ERRORS
    print(f"[gate] errors {r['errors']} vs banked {GATE_ERRORS} (delta {delta:+d}), "
          f"WER {r['wer']}", flush=True)
    assert abs(delta) <= GATE_TOL, (
        f"gate failed: {r['errors']} errors vs banked {GATE_ERRORS}, outside +/-{GATE_TOL}. "
        "The rebuilt kernels do not reproduce the banked environment; do not report the "
        "cross-split numbers from this image.")
    return r


@app.function(image=img, gpu="A100", timeout=12 * 3600, volumes={"/data": vol},
              memory=32768, retries=1)
def bench_split(split: str, limit: int = 0, warmup: int = 10):
    return _run(split, limit, warmup, tag=f"{split}_whisfusion")


@app.local_entrypoint()
def run_gate():
    print(gate.remote())


@app.local_entrypoint()
def bench(split: str = "", limit: int = 0, warmup: int = 10):
    if split not in SPLITS:
        print(f"Pass --split: {' | '.join(sorted(SPLITS))}")
        return
    print(bench_split.remote(split=split, limit=limit, warmup=warmup))
