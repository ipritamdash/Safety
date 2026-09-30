"""data_quality.py — empirical audit of the cached training data (CPU, ~free).

Loads the 0.6B feature shards + transcripts and computes quality stats — no assumptions,
just measured facts about what we actually train on:
  - feature integrity: dim consistency, NaN/Inf, RMS distribution (dead/clipped clips)
  - frame-rate / duration sanity (T/12.5 Hz vs transcript length -> words/sec)
  - transcript hygiene: empty, char/word length, non-ASCII, duplicates
  - train/dev split: counts, disjointness

Run:  modal run modal_apps/data_quality.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy")
app = modal.App("qwen-sdar-dataquality")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, timeout=1800, volumes={"/data": vol}, memory=32768)
def audit():
    import json, collections, math, torch

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    rms_all, frames_all, wps_all = [], [], []
    nan_clips = inf_clips = 0
    dim_counts = collections.Counter()
    empty_txt = nonascii = 0
    charlens, wordlens = [], []
    txt_counter = collections.Counter()
    n = 0
    dev_seen, train_seen = set(), set()
    shard_counts = {}

    for sh in range(4):
        data = torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False)
        shard_counts[sh] = len(data)
        for it in data:
            n += 1
            f = it["features"].float()
            dim_counts[f.shape[-1]] += 1
            if torch.isnan(f).any(): nan_clips += 1
            if torch.isinf(f).any(): inf_clips += 1
            rms = f.pow(2).mean().sqrt().item()
            rms_all.append(rms)
            T = f.shape[0]
            frames_all.append(T)
            txt = it["text"]
            if not txt.strip(): empty_txt += 1
            if not txt.isascii(): nonascii += 1
            wc = len(txt.split())
            charlens.append(len(txt)); wordlens.append(wc)
            dur = T / 12.5
            if dur > 0: wps_all.append(wc / dur)
            txt_counter[txt] += 1
            (dev_seen if it["idx"] in devidx else train_seen).add(it["idx"])

    def pct(xs, p):
        xs = sorted(xs); return round(xs[int(p*(len(xs)-1))], 4)
    def stats(xs):
        return {"n": len(xs), "min": round(min(xs),4), "p05": pct(xs,.05),
                "median": pct(xs,.5), "p95": pct(xs,.95), "max": round(max(xs),4),
                "mean": round(sum(xs)/len(xs),4)}

    dups = {t: c for t, c in txt_counter.items() if c > 1}
    out = {
        "total_clips": n,
        "shard_counts": shard_counts,
        "feature_dims_seen": dict(dim_counts),
        "nan_clips": nan_clips, "inf_clips": inf_clips,
        "rms_distribution": stats(rms_all),
        "rms_dead_lt_0.005": sum(1 for r in rms_all if r < 0.005),
        "frames_per_clip": stats([float(x) for x in frames_all]),
        "implied_duration_sec": {"median": round(pct([float(x) for x in frames_all],.5)/12.5,2),
                                 "min": round(min(frames_all)/12.5,2),
                                 "max": round(max(frames_all)/12.5,2)},
        "words_per_sec": stats(wps_all),
        "wps_suspicious_lt1_or_gt4": sum(1 for w in wps_all if w < 1 or w > 4),
        "transcript_chars": stats([float(x) for x in charlens]),
        "transcript_words": stats([float(x) for x in wordlens]),
        "empty_transcripts": empty_txt,
        "non_ascii_transcripts": nonascii,
        "duplicate_transcript_texts": len(dups),
        "duplicate_examples": dict(list(dups.items())[:5]),
        "dev_clips": len(dev_seen), "train_clips": len(train_seen),
        "dev_train_overlap": len(dev_seen & train_seen),
        "total_hours_est": round(sum(frames_all)/12.5/3600, 1),
    }
    with open("/data/data_quality.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    print(audit.remote())
