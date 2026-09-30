"""Integrity test for the published Hugging Face weights.

WHAT THIS PROVES
  Downloads adapter.pt and lora.pt from the PUBLIC HF repo exactly as a stranger would, builds
  the model through decode.py's own build() -- the code path the model card tells people to use
  -- and decodes clips from LibriSpeech test-clean.

  It then compares each transcript, character for character, against the stored outputs of the
  reported 4.60 decode. Exact agreement proves the published artefact IS the measured model.
  A WER on a handful of clips would prove far less: it could match by luck while the weights
  differ, and it could not distinguish "correct" from "plausible".

  Runs on A100, the same GPU class as the reported decode, so a borderline confidence-commit
  cannot flip on kernel differences alone.

Usage:
  modal run --detach modal_apps/hf_smoke.py::verify            # 40 clips
  modal run --detach modal_apps/hf_smoke.py::verify --n 200
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar", "decode")
)
app = modal.App("qwen-sdar-hfsmoke")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

HF_REPO = "Tachyeon/diffusion-asr"
# The stored per-clip outputs of the reported decode. Same checkpoint, block 2, reference loop.
REFERENCE_PAIRS = "/data/p4_testclean_conv_cand20_pairs.jsonl"


@app.function(image=image, gpu="A100", timeout=2 * 3600, volumes={"/data": vol}, retries=1)
def _verify(n: int, block: int):
    import json
    import types
    import torch
    from huggingface_hub import hf_hub_download

    # 1. Fetch exactly as a stranger would -- no token, public repo, no local checkpoint reused.
    ad_path = hf_hub_download(HF_REPO, "adapter.pt")
    lo_path = hf_hub_download(HF_REPO, "lora.pt")
    print(f"[smoke] downloaded from {HF_REPO}", flush=True)

    ck = torch.load(ad_path, map_location="cpu", weights_only=False)
    print(f"[smoke] adapter: kind={ck.get('adapter_kind')} stride={ck.get('adapter_stride')} "
          f"epoch={ck.get('epoch')}", flush=True)

    # 2. Build through the SHIPPED code path, not a reimplementation of it.
    from decode import build, decode as decode_one
    args = types.SimpleNamespace(adapter=ad_path, lora=lo_path)
    model, tok, embed, adapter = build(args, device="cuda")

    # 3. Reference transcripts from the reported run.
    ref_rows = [json.loads(l) for l in open(REFERENCE_PAIRS) if l.strip()]
    clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    assert len(ref_rows) == len(clips), \
        f"stored pairs {len(ref_rows)} != features {len(clips)}; cannot align"

    n = min(n, len(clips))
    exact, mismatches = 0, []
    for i in range(n):
        hyp = decode_one(clips[i]["features"], model, tok, embed, adapter, BL=block,
                         device="cuda")
        want = ref_rows[i]["hyp"]
        # Alignment guard: the reference text must match, or we are comparing different clips.
        assert ref_rows[i]["ref"] == clips[i]["text"], f"clip {i} misaligned"
        if hyp.strip() == want.strip():
            exact += 1
        else:
            mismatches.append({"i": i, "got": hyp, "want": want})
        if (i + 1) % 10 == 0:
            print(f"[smoke] {i+1}/{n}  exact={exact}", flush=True)

    res = {"repo": HF_REPO, "n_clips": n, "block": block,
           "exact_match": exact, "mismatched": len(mismatches),
           "exact_pct": round(100 * exact / n, 2),
           "examples": mismatches[:5]}
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open("/data/hf_smoke_result.json", "w"), indent=2)
    vol.commit()
    return res


@app.local_entrypoint()
def verify(n: int = 40, block: int = 2):
    r = _verify.remote(n, block)
    print(f"\n{r['exact_match']}/{r['n_clips']} transcripts identical to the reported decode "
          f"({r['exact_pct']}%)")
    if r["mismatched"]:
        print("MISMATCHES -- the published weights do not reproduce the measured model:")
        for m in r["examples"]:
            print(f"  clip {m['i']}\n    got : {m['got']}\n    want: {m['want']}")
    else:
        print("PASS: the published artefact reproduces the reported decode exactly.")
