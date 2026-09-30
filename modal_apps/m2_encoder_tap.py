"""m2_encoder_tap.py — TRACK M2: does an earlier encoder layer beat the final one? (~$5.5)

THE QUESTION. The adapter reads the Qwen3-ASR tower's FINAL layer — a representation tuned
for Qwen's own decoder. ASR literature repeatedly finds mid-tower layers carry more phonetic
detail. This is the last frozen-INPUT question; PLAN_B32 blocks Step 3 on closing it.

PRE-REGISTERED DESIGN:
  * Taps at 1/2 and 3/4 of tower depth (chosen before seeing structure; resolved to concrete
    indices at runtime and recorded).
  * ONE encoder pass captures all taps + final simultaneously (multitap hooks) over exactly
    the clips the screen consumes: the screen's own 2,000-clip training subset + its dev
    split (selection REPLICATED by importing the trainer's load_data, never re-implemented)
    + full dev-clean for probes and the paired-400.
  * GATE before bulk extraction: on 3 clips, multitap 'final' must match the production
    single-hook features (cosine > 0.999, frame counts exact) — proves the multitap path
    changes nothing about the control.
  * Screen arms train the FROZEN Step-3 recipe (ce 1.78 bundle) with only the feature files
    swapped. VERDICT on paired-400: a tap adopts only below 8.00 (the 1.78 band minus its
    width); otherwise M2 closes NULL and the final-layer input freezes with evidence.

Run:  python3 ops/launch.py calmhilo - modal_apps/m2_encoder_tap.py::main
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("torch", "qwen-asr", "datasets", "soundfile", "librosa", "numpy",
                 "huggingface_hub", "pyyaml",
                 "torchcodec")                  # datasets>=3 decodes audio via torchcodec
                                                # NO transformers pin: qwen-asr owns it here;
                                                # the SDAR decoder is never loaded in this app
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
app = modal.App("qwen-sdar-m2-tap")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

TAP_FRACS = (0.5, 0.75)


@app.function(image=img, gpu="A10G", timeout=6 * 3600, volumes={"/data": vol}, memory=32768)
def extract():
    import json, os, torch
    sys.path.insert(0, "/root/train")
    from qwen_sdar.encoder import (load_qwen, extract_features, extract_features_multitap,
                                   tower_layers)

    qm = load_qwen(device="cuda:0")
    L = len(tower_layers(qm))
    taps = sorted({max(0, round(f * L) - 1) for f in TAP_FRACS})
    print(f"[m2] tower has {L} layers; taps resolved to {taps} (fracs {TAP_FRACS})", flush=True)

    # ---- which clips does the screen actually consume? Ask the trainer itself. ----------
    from train_sft import load_cfg, load_data
    cfg = load_cfg("/root/train/sft_b32_screen.yaml", [])
    d, t = cfg["data"], cfg["train"]
    d.setdefault("subset_seed", t["seed"])            # the trainer's exact merge (line 334-335)
    d["dev_n"], d["dev_clean_n"] = t["dev_n"], t["dev_clean_n"]
    train_clips, _dev_clean_sel, _witness = load_data(d)
    devidx = set(json.load(open(f"/data/{cfg['data']['dev_split']}"))["dev_indices"])
    need_idx = {c["idx"] for c in train_clips} | devidx
    check_texts = {c["idx"]: c["text"] for c in train_clips}
    print(f"[m2] screen consumes {len(train_clips)} train + {len(devidx)} shard-dev clips",
          flush=True)

    # ---- GATE: multitap 'final' == production single-hook features ----------------------
    from datasets import load_dataset
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    it = iter(ds)
    for gi in range(3):
        ex = next(it)
        a = (ex["audio"]["array"], ex["audio"]["sampling_rate"])
        ref = extract_features(qm, a)
        multi = extract_features_multitap(qm, a, taps)
        assert multi["final"].shape == ref.shape, "gate: frame/dim mismatch"
        cos = float(torch.nn.functional.cosine_similarity(
            multi["final"].flatten(), ref.flatten(), dim=0))
        assert cos > 0.999, f"gate: multitap final diverges from production (cos {cos})"
        print(f"[gate] clip {gi}: cos {cos:.6f} ok", flush=True)

    # ---- bulk: train-split clips (stream position == idx, the prep_features convention) --
    # RESUME: a cancelled run may already have written these (the expensive pass). Skip if so.
    if all(os.path.exists(f"/data/m2_tap{k}_trainsplit.pt") for k in taps):
        print("[m2] train-split taps already on volume — skipping to dev-clean", flush=True)
        need_idx = set()
    out = {k: [] for k in taps}
    n_got = 0
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    for idx, ex in enumerate(ds):
        if idx not in need_idx:
            continue
        a = (ex["audio"]["array"], ex["audio"]["sampling_rate"])
        multi = extract_features_multitap(qm, a, taps)
        txt = ex["text"].lower()
        for k in taps:
            out[k].append({"idx": idx, "text": txt,
                           "features": multi[k].to(torch.float16)})
        n_got += 1
        if n_got % 250 == 0:
            print(f"[m2] train-split {n_got}/{len(need_idx)}", flush=True)
        if n_got == len(need_idx):
            break
    if need_idx:
        assert n_got == len(need_idx), f"stream ended early: {n_got}/{len(need_idx)}"
    # cross-check the trainer's texts match what we extracted (idx convention holds)
    if need_idx:
        got_texts = {c["idx"]: c["text"] for c in out[taps[0]]}
        mism = sum(1 for i, t in check_texts.items() if got_texts.get(i) != t)
        assert mism == 0, f"{mism} idx->text mismatches — stream/idx convention broken"
        for k in taps:
            torch.save(out[k], f"/data/m2_tap{k}_trainsplit.pt")

    # ---- dev-clean (probes + paired-400) ------------------------------------------------
    dc = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    ds2 = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    outdc = {k: [] for k in taps}
    for idx, ex in enumerate(ds2):
        a = (ex["audio"]["array"], ex["audio"]["sampling_rate"])
        multi = extract_features_multitap(qm, a, taps)
        for k in taps:
            outdc[k].append({"idx": idx, "text": ex["text"].lower(),
                             "spk": str(ex["speaker_id"]),
                             "features": multi[k].to(torch.float16)})
        if (idx + 1) % 250 == 0:
            print(f"[m2] dev-clean {idx+1}/{len(dc)}", flush=True)
    assert len(outdc[taps[0]]) == len(dc), f"dev-clean count {len(outdc[taps[0]])} != {len(dc)}"
    ref_texts = [c["text"] for c in dc]
    new_texts = [c["text"] for c in outdc[taps[0]]]
    assert ref_texts == new_texts, "dev-clean order/text mismatch vs production features"
    for k in taps:
        torch.save(outdc[k], f"/data/m2_tap{k}_dev_clean.pt")
    with open("/data/m2_extract_manifest.json", "w") as f:
        json.dump({"tower_layers": L, "taps": taps, "n_trainsplit": n_got,
                   "n_dev_clean": len(dc)}, f, indent=2)
    vol.commit()
    return {"L": L, "taps": taps, "n_trainsplit": n_got, "n_dev_clean": len(dc)}


@app.local_entrypoint()
def main():
    # SPAWN, never .remote(): a blocking call propagates client cancellation to the remote
    # task (this cost one 2,300-clip extraction on 2026-08-09). Poll the volume instead.
    fc = extract.spawn()
    print(f"spawned m2 extract -> {fc.object_id}; poll /data/m2_extract_manifest.json")
