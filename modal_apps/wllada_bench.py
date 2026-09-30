"""wllada_bench.py — Whisper-LLaDA on the canonical RTF+WER protocol, on one H100.

WHAT THIS MEASURES
  Whisper-LLaDA (arXiv 2509.16622, github.com/liuzhan22/Diffusion-ASR) on full
  LibriSpeech test-clean (2,620), test-other (2,939) and FLEURS en_us (647),
  through `artifacts/wllada_2026-09-08/bench_rtf_wllada.py` — a copy of
  `engine/jet/bench_rtf_h100.py` with one added system adapter, the same way the
  Parakeet rows were run. Same timing loop, same scorer, same JSON schema, so the
  row is directly comparable in WER with every other row we have measured.

WHY THE CONFIG IS WHAT IT IS
  The paper's headline 2.25/4.94 is a CASCADE DELIBERATION result: it edits
  Whisper-LLaMA transcripts, and neither that model nor its transcripts are
  released, so it cannot be reproduced from public artifacts. What is reproducible
  is standalone decoding, and we run the paper's best standalone setting:
  semi-autoregressive, gen_len 128 in blocks of 32, 128 total steps
  (paper Fig. 3 / Sec. 4.4: 2.40 test-clean, 4.96 test-other). That is also the
  setting most like our own system, and choosing a baseline's best setting is the
  comparison we want to lose or win on honestly. `pure_diffusion` (128-wide block,
  64 steps, paper 2.82/5.79) is available as a second configuration.

THE TRAP THIS CODE AVOIDS
  The checkpoint stores LoRA under peft's '.default.' key names, which only
  peft >= 0.4 emits, while the repo's environment.yaml pins peft==0.3.0. Since the
  loader uses strict=False, that pin would drop all 192 LoRA tensors in silence and
  benchmark a bare LLaDA. Verified by inspecting the checkpoint (271 tensors: 192
  LoRA + 76 Q-Former + 2 proj + 1 query) and by building a LoRA model under both
  versions. We pin a modern peft and ASSERT full key coverage before decoding.

RTF COMPARABILITY
  This is a new environment (Modal H100 SXM). Per docs/BENCHMARKS.md Sec. 2 an RTF
  measured here is never merged with, or ratio'd against, another round. So every
  split also runs an ANCHOR system already present in our table (SenseVoiceSmall)
  in the same session on the same card, which turns the LLaDA rate into a ratio
  against a known row instead of a free-floating number. WER needs no anchor: it is
  environment-insensitive and is the cross-round correctness gate.

LAUNCH (survives the laptop dying — the work runs server-side):
  modal deploy modal_apps/wllada_bench.py
  python3 modal_apps/wllada_bench.py prep            # CPU: data + weights
  python3 modal_apps/wllada_bench.py gate            # H100, minutes: the correctness gate
  python3 modal_apps/wllada_bench.py run             # H100: the three splits + anchors
  python3 modal_apps/wllada_bench.py status          # poll results from the volume
"""
import json
import os
import pathlib
import sys

import modal

APP = "wllada-bench"
app = modal.App(APP)
vol = modal.Volume.from_name("wllada-bench", create_if_missing=True)

VOL = "/vol"
HF = f"{VOL}/hf"
CKPT = f"{VOL}/ckpt/whisper-large-v3-llada-checkpoint_best_epoch_143.pth"
CKPT_BYTES = 495144242          # verified on the local download
GDRIVE_ID = "1btAsCXTHQApnRcl_k5Wfn0zSD08yXHZh"

LLADA_REPO = "GSAI-ML/LLaDA-8B-Instruct"
WHISPER_REPO = "openai/whisper-large-v3"
BERT_REPO = "bert-base-uncased"          # Q-Former init; undocumented in their README

# split -> (audio root on the volume, exact clip count asserted by the harness)
SPLITS = {
    "testclean": (f"{VOL}/audio/LibriSpeech/test-clean", 2620),
    "testother": (f"{VOL}/audio/LibriSpeech/test-other", 2939),
    "fleurs":    (f"{VOL}/audio/FLEURS/test", 647),
}

# Whisper-LLaDA decode configurations. steps is the TOTAL budget; the model divides
# it by the number of blocks internally (gen_len // block_length).
CONFIGS = {
    # paper Sec. 4.4 best standalone: 4 sub-blocks x 32 steps -> 2.40 / 4.96
    "semiar":   {"WLLADA_MODE": "decoding", "WLLADA_STEPS": "128", "WLLADA_BLOCK": "32"},
    # paper Table 1, 64-step pure diffusion -> 2.82 / 5.79
    "diffusion": {"WLLADA_MODE": "decoding", "WLLADA_STEPS": "64", "WLLADA_BLOCK": "128"},
}

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_DRIVER = str(_ROOT / "artifacts/wllada_2026-09-08/bench_rtf_wllada.py")
_FLEURS = str(_ROOT / "ops/fleurs_to_librispeech_layout.py")

_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "wget")
    .pip_install("soundfile", "librosa", "jiwer==4.0.0", "whisper_normalizer==0.1.15")
    .env({"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "1",
          # bert-base-uncased 404s on its xet-read-token endpoint; the plain HTTP
          # path works. Xet buys nothing here and costs the whole prep step.
          "HF_HUB_DISABLE_XET": "1"})
)

img_cpu = (_base.pip_install("gdown", "huggingface_hub[hf_transfer]",
                             # datasets>=4 decodes audio through torchcodec; the 3.x line
                             # decodes with soundfile, which is the path that produced our
                             # existing FLEURS rows. Keep FLEURS byte-identical to them.
                             "datasets==3.6.0", "requests")
           # CPU-only torch: prep_models load-verifies the checkpoint (house rule 3,
           # every transfer is proven by loading it), and the CUDA wheel would be 2.5 GB
           # of dead weight on a CPU container.
           .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cpu")
           .add_local_file(_FLEURS, "/root/fleurs_to_librispeech_layout.py", copy=True))

# torch/transformers follow the repo's environment.yaml; peft deliberately does NOT
# (see module docstring). numpy<2 is our house pin and is compatible here.
img_gpu = (
    _base.pip_install(
        "torch==2.7.1", "torchaudio==2.7.1",
        "transformers==4.53.2", "tokenizers==0.21.2", "accelerate==1.8.1",
        "peft==0.15.2", "safetensors", "sentencepiece", "einops", "numpy<2",
        "huggingface_hub[hf_transfer]",
    )
    .add_local_file(_DRIVER, "/root/bench_rtf_wllada.py", copy=True)
    .add_local_dir(str(_ROOT / "baselines/whisper_llada"), "/root/whisper_llada", copy=True)
)

img_anchor = (
    # funasr extracts fbank through torchaudio (or the kaldi-native-fbank fallback);
    # without one it raises at the first clip, after the model has already loaded.
    _base.pip_install("torch==2.7.1", "torchaudio==2.7.1", "kaldi-native-fbank",
                      "funasr", "huggingface_hub[hf_transfer]")
    .add_local_file(_DRIVER, "/root/bench_rtf_wllada.py", copy=True)
)


# --------------------------------------------------------------------------- prep

@app.function(image=img_cpu, volumes={VOL: vol}, timeout=6 * 3600, cpu=4, memory=16384)
def prep_data():
    """LibriSpeech from OpenSLR tarballs, FLEURS into the same layout. Idempotent."""
    import glob
    import subprocess
    out = {}
    for split, tar in (("test-clean", 2620), ("test-other", 2939)):
        dest = f"{VOL}/audio/LibriSpeech/{split}"
        have = glob.glob(f"{dest}/*/*/*.flac")
        if len(have) == tar:
            print(f"[data] {split}: {tar} clips already present", flush=True)
            out[split] = tar
            continue
        os.makedirs(f"{VOL}/audio", exist_ok=True)
        tgz = f"/tmp/{split}.tar.gz"
        url = f"https://www.openslr.org/resources/12/{split}.tar.gz"
        print(f"[data] fetching {url}", flush=True)
        subprocess.run(["wget", "-q", "-O", tgz, url], check=True)
        subprocess.run(["tar", "xzf", tgz, "-C", f"{VOL}/audio"], check=True)
        got = len(glob.glob(f"{dest}/*/*/*.flac"))
        assert got == tar, f"extracted {got} clips into {dest}, expected {tar}"
        print(f"[data] {split}: {got} clips", flush=True)
        out[split] = got
        os.remove(tgz)
        vol.commit()

    fl = f"{VOL}/audio/FLEURS/test"
    have = glob.glob(f"{fl}/*/*/*.flac")
    if len(have) == 647:
        print("[data] fleurs: 647 clips already present", flush=True)
        out["fleurs"] = 647
    else:
        # ship the repo's own converter verbatim so FLEURS and LibriSpeech share a path
        subprocess.run([sys.executable, "/root/fleurs_to_librispeech_layout.py",
                        "--out", fl, "--expect-n", "647"], check=True)
        got = len(glob.glob(f"{fl}/*/*/*.flac"))
        assert got == 647, f"fleurs wrote {got}, expected 647"
        out["fleurs"] = got
    vol.commit()

    # how many clips exceed the model's hard 30 s truncation (a disclosure, not a bug)
    import soundfile as sf
    for split, (root, n) in SPLITS.items():
        durs = []
        for f in glob.glob(f"{root}/*/*/*.flac"):
            info = sf.info(f)
            durs.append(info.frames / info.samplerate)
        over = [d for d in durs if d > 30.0]
        out[f"{split}_over30s"] = len(over)
        out[f"{split}_audio_seconds"] = round(sum(durs), 1)
        out[f"{split}_max_s"] = round(max(durs), 2)
        print(f"[data] {split}: {len(durs)} clips, {sum(durs)/3600:.2f} h, "
              f"max {max(durs):.1f}s, {len(over)} over 30s", flush=True)
    with open(f"{VOL}/data_manifest.json", "w") as f:
        json.dump(out, f, indent=1)
    vol.commit()
    return out


@app.function(image=img_cpu, volumes={VOL: vol}, timeout=6 * 3600, cpu=4, memory=32768)
def prep_models():
    """Checkpoint from Drive + the three HF repos, into the volume. Idempotent."""
    import gdown
    from huggingface_hub import snapshot_download
    os.makedirs(f"{VOL}/ckpt", exist_ok=True)
    if os.path.exists(CKPT) and os.path.getsize(CKPT) == CKPT_BYTES:
        print(f"[models] checkpoint present, {CKPT_BYTES} bytes", flush=True)
    else:
        gdown.download(id=GDRIVE_ID, output=CKPT, quiet=False)
        got = os.path.getsize(CKPT)
        assert got == CKPT_BYTES, f"checkpoint is {got} bytes, expected {CKPT_BYTES}"
        vol.commit()

    # load-verify: house rule 3, every transfer is checked by actually loading it
    import torch
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["model"]
    n_lora = sum(1 for k in sd if "lora" in k.lower())
    assert len(sd) == 271 and n_lora == 192, f"checkpoint shape changed: {len(sd)}/{n_lora}"
    assert any(".default." in k for k in sd if "lora" in k.lower()), \
        "LoRA keys lack '.default.' — the peft pin assumption must be revisited"
    print(f"[models] checkpoint verified: {len(sd)} tensors, {n_lora} LoRA, '.default.' naming",
          flush=True)

    for repo in (LLADA_REPO, WHISPER_REPO, BERT_REPO):
        print(f"[models] snapshot {repo}", flush=True)
        snapshot_download(repo_id=repo)   # HF_HOME governs; do NOT pass cache_dir (it bypasses hub/)
        vol.commit()
    return {"ckpt_bytes": os.path.getsize(CKPT), "tensors": len(sd), "lora": n_lora}


# --------------------------------------------------------------------------- gate

@app.function(image=img_gpu, gpu="H100", volumes={VOL: vol}, timeout=3600,
              memory=32768, retries=0)
def gate(config: str = "semiar", n: int = 8):
    """Build the model, prove the LoRA loaded, decode a few clips. Cheap, and it is
    the only thing standing between a config typo and hours of wasted H100."""
    import glob
    import subprocess
    env = _env(config)
    root, _ = SPLITS["testclean"]
    out = f"{VOL}/results/gate_{config}.json"
    cmd = [sys.executable, "/root/bench_rtf_wllada.py", "--system", "whisper_llada",
           "--audio", root, "--out", out, "--limit", str(n), "--warmup", "2",
           "--expect", "2620"]
    print("[gate]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, **env})
    vol.commit()
    res = json.load(open(out))
    hyps = [json.loads(l) for l in open(out.replace(".json", "_hyps.jsonl"))]
    for h in hyps[:5]:
        print(f"  REF: {h['ref'][:90]}\n  HYP: {h['hyp'][:90]}\n", flush=True)
    print("[gate]", json.dumps(res), flush=True)
    return res


# --------------------------------------------------------------------------- bench

def _env(config: str) -> dict:
    assert config in CONFIGS, f"unknown config {config}; have {sorted(CONFIGS)}"
    return {**CONFIGS[config],
            "WLLADA_REPO": "/root/whisper_llada",
            "WLLADA_CKPT": CKPT,
            "WLLADA_WHISPER": WHISPER_REPO,
            "WLLADA_LLADA": LLADA_REPO,
            "WLLADA_GEN_LEN": "128",
            "HF_HOME": HF}


@app.function(image=img_gpu, gpu="H100", volumes={VOL: vol}, timeout=24 * 3600,
              memory=32768, retries=0)
def bench(split: str, config: str = "semiar", limit: int = 0):
    """One split, full set, canonical protocol. Timeout is the 24 h Modal maximum."""
    import subprocess
    root, expect = SPLITS[split]
    tag = f"whisper_llada_{config}_{split}"
    out = f"{VOL}/results/{tag}.json"
    if os.path.exists(out):
        print(f"[bench] {tag} already done, skipping", flush=True)
        return json.load(open(out))
    cmd = [sys.executable, "/root/bench_rtf_wllada.py", "--system", "whisper_llada",
           "--audio", root, "--out", out, "--expect", str(expect)]
    if limit:
        cmd += ["--limit", str(limit)]
    print("[bench]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, **_env(config)})
    vol.commit()
    res = json.load(open(out))
    print("[bench]", json.dumps(res), flush=True)
    return res


@app.function(image=img_anchor, gpu="H100", volumes={VOL: vol}, timeout=6 * 3600,
              memory=32768, retries=0)
def anchor(split: str):
    """SenseVoiceSmall on the same card, so the LLaDA rate can be read as a ratio
    against a row we already publish instead of a number from an unrelated box."""
    import subprocess
    root, expect = SPLITS[split]
    out = f"{VOL}/results/anchor_sensevoice_{split}.json"
    if os.path.exists(out):
        print(f"[anchor] {split} already done", flush=True)
        return json.load(open(out))
    cmd = [sys.executable, "/root/bench_rtf_wllada.py", "--system", "sensevoice_small",
           "--audio", root, "--out", out, "--expect", str(expect)]
    print("[anchor]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=dict(os.environ))
    vol.commit()
    res = json.load(open(out))
    print("[anchor]", json.dumps(res), flush=True)
    return res


@app.function(image=img_cpu, volumes={VOL: vol}, timeout=600)
def collect():
    import glob
    res = {}
    for f in sorted(glob.glob(f"{VOL}/results/*.json")):
        res[os.path.basename(f)[:-5]] = json.load(open(f))
    return res


# --------------------------------------------------------------------------- cli

def _fn(name):
    return modal.Function.from_name(APP, name)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "status"
    if what == "prep":
        a = _fn("prep_data").spawn()
        b = _fn("prep_models").spawn()
        print("spawned prep_data", a.object_id, "| prep_models", b.object_id)
    elif what == "gate":
        print(_fn("gate").remote(config=sys.argv[2] if len(sys.argv) > 2 else "semiar"))
    elif what == "run":
        cfg = sys.argv[2] if len(sys.argv) > 2 else "semiar"
        # test-clean alone on its own container (it carries the headline rate);
        # test-other and FLEURS on a second, sequentially, as the owner asked.
        h = _fn("bench").spawn(split="testclean", config=cfg)
        print("spawned testclean", h.object_id)
        for s in ("testother", "fleurs"):
            print("spawned", s, _fn("bench").spawn(split=s, config=cfg).object_id)
        for s in SPLITS:
            print("spawned anchor", s, _fn("anchor").spawn(split=s).object_id)
    elif what == "status":
        print(json.dumps(_fn("collect").remote(), indent=1))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
