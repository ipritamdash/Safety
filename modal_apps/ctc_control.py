"""ctc_control.py -- greedy CTC decode from the grounding head, full dev-clean.

WHY. The paper's strongest open question is what the frozen diffusion decoder contributes
over the same encoder, adapter and 100 hours with no language model at all. The stage-1 CTC
head answers it: its output projection is the decoder's own frozen token embeddings, its
inputs are the same adapter outputs the diffusion decode conditions on, and greedy argmax
plus CTC collapse needs no decoder forward at all. A banked 300-clip probe with this
adapter measured CTC-greedy 9.434 against 4.284 for the diffusion decode on the same clips
(the probe's artifact does not record which split); this run measures the full selection
set, per the no-subsets rule.

PROVENANCE. The features are the stored `dev_clean_feats.pt` copied byte-for-byte from the
original volume -- the exact file every selection decode read -- and the adapter is the
champion `p100_sft_avg.pt`, SHA-verified against `artifacts/p100_champion_chain/MANIFEST.sha16`
before upload. The greedy path is `ctc_greedy_ids` from `train/sft_loss.py`, the single
source of truth the trainer itself used; nothing is reimplemented here.

Run:
  modal deploy modal_apps/ctc_control.py           (workspace with budget)
  python -c "import modal; print(modal.Function.from_name('ctc-control','run').remote())"
"""
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

app = modal.App("ctc-control")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# transformers is pinned to the research-fleet version (full_decode and the banked probe
# ran 4.52.3, and sdar.py's loading patches were written against 4.52.x); the engine env's
# 4.57.6 is a different lineage and is not what produced the probe number.
img = (
    modal.Image.debian_slim(python_version="3.11")
    # Mirrors full_decode.py's dec_image pip set exactly -- the image that loads this
    # SDAR checkpoint in production. The earlier torch==2.4.0 pin broke post_init.
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15")
    # The real package __init__ imports .encoder, which this image deliberately omits
    # (the features are precomputed); a minimal init keeps the sdar/adapter imports working.
    .run_commands("mkdir -p /root/qwen_sdar && printf '' > /root/qwen_sdar/__init__.py")
    .add_local_file(str(ROOT / "qwen_sdar/sdar.py"), "/root/qwen_sdar/sdar.py", copy=True)
    .add_local_file(str(ROOT / "qwen_sdar/adapter.py"), "/root/qwen_sdar/adapter.py", copy=True)
    .add_local_file(str(ROOT / "train/sft_loss.py"), "/root/sft_loss.py", copy=True)
    .add_local_file(str(ROOT / "train/wer.py"), "/root/wer.py", copy=True)
    .add_local_file(str(ROOT / "artifacts/p100_champion_chain/p100_sft_avg.pt"),
                    "/root/p100_sft_avg.pt", copy=True)
)

EXPECT_CLIPS = 2703  # full LibriSpeech dev-clean


@app.function(image=img, gpu="A100", timeout=2 * 3600, volumes={"/data": vol}, memory=32768)
def run():
    import hashlib
    import json

    import torch
    sys.path.insert(0, "/root")
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from sft_loss import ctc_greedy_ids
    from wer import corpus_wer

    dev = "cuda"
    nrm = EnglishTextNormalizer()

    # Adapter identity, against the champion manifest value for p100_sft_avg.pt.
    sha = hashlib.sha256(open("/root/p100_sft_avg.pt", "rb").read()).hexdigest()[:16]
    assert sha == "26e032f3dbe62a4a", f"adapter sha {sha} != champion manifest 26e032f3dbe62a4a"
    print(f"[ctc] adapter sha16={sha} (matches champion manifest)", flush=True)

    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
    model.requires_grad_(False)
    model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size

    st = torch.load("/root/p100_sft_avg.pt", weights_only=False, map_location=dev)
    for k in ("log_s", "blank_w", "blank_b"):
        assert k in st, f"adapter has no {k} -- not a grounded checkpoint"
    adapter = Adapter(in_dim=int(st.get("in_dim") or 1024), out_dim=H,
                      stride=st.get("adapter_stride", 1),
                      adapter_kind=st.get("adapter_kind", "conv"),
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    adapter.load_state_dict(st["adapter"])
    adapter.eval()
    E = embed.weight.detach().float()
    log_s = st["log_s"].to(dev).float()
    blank_w = st["blank_w"].to(dev).float()
    blank_b = st["blank_b"].to(dev).float()
    print(f"[ctc] head loaded: s={float(torch.exp(log_s)):.3f} vocab={E.shape[0]}(+blank) "
          f"stride={st.get('adapter_stride', 1)}", flush=True)

    fsha = hashlib.sha256(open("/data/dev_clean_feats.pt", "rb").read()).hexdigest()[:16]
    assert fsha == "5c847d029c6f8bf8", (
        f"feats sha {fsha} != 5c847d029c6f8bf8 (the original volume's dev_clean_feats.pt)")
    print(f"[ctc] feats sha16={fsha} (matches the original volume's file)", flush=True)
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    assert len(clips) == EXPECT_CLIPS, f"expected {EXPECT_CLIPS} dev-clean clips, got {len(clips)}"

    pairs = []
    with torch.no_grad():
        for i, c in enumerate(clips):
            h = adapter(c["features"].to(dev).float())
            ids = ctc_greedy_ids(h, E, log_s, blank_w, blank_b)
            hyp = tok.decode(ids, skip_special_tokens=True).strip()
            pairs.append((c["text"], hyp))
            if (i + 1) % 500 == 0:
                print(f"[ctc] {i + 1}/{len(clips)}", flush=True)

    wer = corpus_wer(pairs, nrm)
    import transformers
    res = {"system": "ctc_greedy_control", "adapter_sha16": sha,
           "sdar": f"{SDAR_REPO}@{SDAR_REVISION}",
           "env": {"torch": torch.__version__, "transformers": transformers.__version__},
           "feats": "dev_clean_feats.pt", "feats_sha16": fsha,
           "n_clips": len(pairs), "norm_corpus_wer": round(wer, 3),
           "greedy_path": "train/sft_loss.ctc_greedy_ids (trainer's own implementation)",
           "note": "no diffusion decoder forward; encoder+adapter+argmax+CTC collapse only"}
    print(json.dumps(res, indent=1), flush=True)
    with open("/data/ctc_control_devclean.json", "w") as f:
        json.dump(res, f)
    with open("/data/ctc_control_devclean_pairs.jsonl", "w") as f:
        for r, hyp in pairs:
            f.write(json.dumps({"ref": r, "hyp": hyp}) + "\n")
    vol.commit()
    return res
