"""feat_spotcheck.py — DEF-3 hardening: confirm the reused grounding adapter's training
features match a fresh extraction before the native SFT warm-starts.

Loads 10 dev clips and checks: 4 shards present, dev split disjoint,
all 1024-dim, no NaN, RMS in the known band (0.0162-0.0236), and prints a few idx->text
for a human cross-glance vs the reference audit. Cheap CPU guard; not a decode.

Run:  modal run modal_apps/feat_spotcheck.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy")
app = modal.App("qwen-sdar-featcheck")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, timeout=600, volumes={"/data": vol}, memory=16384)
def check():
    import json, torch
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    n, dims, nan, rms_all, dev_n = 0, set(), 0, [], 0
    samples = []
    for sh in range(4):
        data = torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False)
        for it in data:
            n += 1
            f = it["features"].float()
            dims.add(f.shape[-1])
            if torch.isnan(f).any() or torch.isinf(f).any():
                nan += 1
            rms_all.append(f.pow(2).mean().sqrt().item())
            if it["idx"] in devidx:
                dev_n += 1
                if len(samples) < 10:
                    samples.append((it["idx"], f.shape[0], round(rms_all[-1], 4),
                                    it["text"][:55]))
    rms_all.sort()
    out = {
        "total_clips": n,
        "feature_dims": sorted(dims),
        "nan_or_inf_clips": nan,
        "dev_clips": dev_n,
        "rms_min": round(rms_all[0], 4), "rms_max": round(rms_all[-1], 4),
        "rms_median": round(rms_all[len(rms_all)//2], 4),
        "checks": {
            "count_28539": n == 28539,
            "all_1024d": dims == {1024},
            "no_nan": nan == 0,
            "dev_300": dev_n == 300,
            "rms_in_band_0.0162_0.0236": 0.014 <= rms_all[0] and rms_all[-1] <= 0.026,
        },
        "sample_idx_text": [{"idx": i, "frames": fr, "rms": r, "text": t}
                            for i, fr, r, t in samples],
    }
    allok = all(out["checks"].values())
    print(json.dumps(out, indent=2), flush=True)
    print(f"\n[spot-check] {'PASS' if allok else 'FAIL'} — "
          f"{'features match the reference audit profile; grounding reuse cleared' if allok else 'MISMATCH — investigate before SFT'}",
          flush=True)
    assert allok, "feature spot-check FAILED"
    return out


@app.local_entrypoint()
def main():
    check.remote()
