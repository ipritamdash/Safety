"""data_check.py — G6 data-quality gate (~$0.10 CPU): content-level validation of every
training/eval file the phase will consume, run ON the volume that will serve them.

Beyond stage.py's checksums (bytes moved intact), this asserts the DATA is right:
counts, index integrity, split disjointness, feature sanity, transcript hygiene.
Hard gate: any FAIL blocks the launch. Report -> /data/g6_data_quality.json.

Run:  MODAL_PROFILE=<target> modal run modal_apps/data_check.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

app = modal.App("qwen-sdar-g6-datacheck")
vol = modal.Volume.from_name("qwen-sdar-data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy")

SHARDS = [f"feats100h_shard{i}.pt" for i in range(4)]
ALLOWED = set("abcdefghijklmnopqrstuvwxyz' ")


@app.function(image=img, volumes={"/data": vol}, timeout=3600, memory=49152)
def check():
    import json, torch, collections
    R = {"checks": [], "fail": 0}

    def ck(name, ok, detail=""):
        R["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:200]})
        R["fail"] += 0 if ok else 1
        print(("  PASS  " if ok else "  FAIL  ") + name, "" if ok else detail, flush=True)

    clips = []
    for sh in SHARDS:
        part = torch.load(f"/data/{sh}", weights_only=False)
        ck(f"{sh} loads", True, f"{len(part)} clips")
        clips.extend(part)
    ck("total clip count == 28539 (full train-clean-100)", len(clips) == 28539, len(clips))
    idxs = [c["idx"] for c in clips]
    ck("indices unique", len(set(idxs)) == len(idxs))
    ck("indices contiguous 0..N-1", set(idxs) == set(range(len(clips))),
       f"min {min(idxs)} max {max(idxs)}")
    dev = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    ck("dev split within range, size sane", dev <= set(idxs) and 100 <= len(dev) <= 1000,
       len(dev))
    # transcripts
    bad_char = [c["idx"] for c in clips if set(c["text"]) - ALLOWED][:5]
    ck("transcripts lowercase a-z + apostrophe + space only", not bad_char, bad_char)
    empty = sum(1 for c in clips if not c["text"].strip())
    ck("no empty transcripts", empty == 0, empty)
    dups = len(clips) - len({c["text"] for c in clips})
    ck("duplicate transcript rate < 2%", dups < 0.02 * len(clips), f"{dups} dups")
    # features: sample every 50th clip fully, all clips cheaply
    rms_lo = rms_hi = ratio_bad = nonfin = short = 0
    for i, c in enumerate(clips):
        f = c["features"]
        if f.shape[0] < 4:
            short += 1
        if i % 50 == 0:
            ff = f.float()
            if not torch.isfinite(ff).all():
                nonfin += 1
            r = float(ff.pow(2).mean().sqrt())
            if r < 0.003:
                rms_lo += 1
            if r > 0.2:
                rms_hi += 1
            # 12.5Hz frames vs words: reading speed bounds (~0.8-6 words/sec)
            wps = len(c["text"].split()) / (f.shape[0] / 12.5)
            if not (0.5 < wps < 7.5):
                ratio_bad += 1
    ck("no non-finite features (sampled 1/50)", nonfin == 0, nonfin)
    ck("feature RMS in expected band (sampled)", rms_lo + rms_hi == 0,
       f"low {rms_lo} high {rms_hi}")
    ck("frames-vs-words ratio plausible (sampled)", ratio_bad == 0, ratio_bad)
    ck("no degenerate short clips (<4 frames)", short == 0, short)
    # dev_clean
    dc = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    ck("dev_clean 2703 clips", len(dc) == 2703, len(dc))
    ck("dev_clean 40 speakers", len({c["spk"] for c in dc}) == 40)
    ck("dev_clean texts disjoint from train shards (leak check)",
       not ({c["text"] for c in dc} & {c["text"] for c in clips}),
       "OVERLAP FOUND" if ({c["text"] for c in dc} & {c["text"] for c in clips}) else "")
    R["verdict"] = "PASS" if R["fail"] == 0 else f"FAIL ({R['fail']})"
    with open("/data/g6_data_quality.json", "w") as f:
        json.dump(R, f, indent=1)
    vol.commit()
    print("G6 DATA QUALITY:", R["verdict"], flush=True)
    return {"verdict": R["verdict"], "fail": R["fail"]}


@app.local_entrypoint()
def main():
    print(check.remote())
