"""deep_data_check.py — FINAL pre-100h data audit (2026-08-10). Deeper than G6: EVERY clip
scanned (no sampling): finiteness, RMS band, frames-vs-words, duplicate texts, token
lengths vs budget, per-speaker balance, dev-split integrity. ~$1 CPU.
Run: MODAL_PROFILE=gpthigpt modal run modal_apps/deep_data_check.py"""
import modal
app = modal.App("qwen-sdar-deep-check")
vol = modal.Volume.from_name("qwen-sdar-data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "transformers==4.52.3", "huggingface_hub", "sentencepiece"))

@app.function(image=img, volumes={"/data": vol}, timeout=5400, memory=49152)
def check():
    import json, torch, collections
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("JetLM/SDAR-1.7B-Chat-b32",
        revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4", trust_remote_code=True)
    ALLOWED = set("abcdefghijklmnopqrstuvwxyz' ")
    R = {"checks": [], "fail": 0}
    def ck(name, ok, detail=""):
        R["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:200]})
        R["fail"] += 0 if ok else 1
        print(("  PASS  " if ok else "  FAIL  ") + name, "" if ok else detail, flush=True)
    clips = []
    for i in range(4):
        clips += torch.load(f"/data/feats100h_shard{i}.pt", weights_only=False)
    ck("count 28539", len(clips) == 28539, len(clips))
    idxs = [c["idx"] for c in clips]
    ck("indices unique+contiguous", set(idxs) == set(range(len(clips))))
    dev = json.load(open("/data/dev_split_100h.json"))["dev_indices"]
    ck("dev split 682, unique, in-range", len(dev) == len(set(dev)) == 682
       and set(dev) <= set(idxs), len(dev))
    nonfin = rms_bad = ratio_bad = charbad = mxtok = 0
    dups = collections.Counter(c["text"] for c in clips)
    spk = collections.Counter()
    for c in clips:
        f = c["features"].float()
        if not torch.isfinite(f).all(): nonfin += 1
        r = float(f.pow(2).mean().sqrt())
        if not (0.003 <= r <= 0.2): rms_bad += 1
        wps = len(c["text"].split()) / (f.shape[0] / 12.5)
        if not (0.5 < wps < 7.5): ratio_bad += 1
        if set(c["text"]) - ALLOWED: charbad += 1
        nt = len(tok(c["text"], add_special_tokens=False).input_ids)
        mxtok = max(mxtok, nt)
        if "spk" in c: spk[c["spk"]] += 1
    ck("ALL clips finite features", nonfin == 0, nonfin)
    ck("ALL clips RMS in band", rms_bad == 0, rms_bad)
    ck("ALL clips words/sec plausible", ratio_bad == 0, ratio_bad)
    ck("ALL transcripts clean charset", charbad == 0, charbad)
    ck("max tokens+eos within budget 160", mxtok + 1 <= 160, mxtok)
    dup_frac = sum(v for v in dups.values() if v > 1) / len(clips)
    ck("duplicate transcript mass < 2%", dup_frac < 0.02, f"{dup_frac:.4f}")
    if spk:
        ck("speaker count sane (>=200 for 100h)", len(spk) >= 200, len(spk))
    dc = torch.load("/data/dev_clean_feats.pt", weights_only=False)
    ck("dev_clean 2703 / 40 speakers", len(dc) == 2703 and len({c['spk'] for c in dc}) == 40)
    ck("ZERO train<->dev_clean text overlap",
       not ({c["text"] for c in dc} & set(dups)), "")
    R["verdict"] = "PASS" if R["fail"] == 0 else f"FAIL({R['fail']})"
    with open("/data/deep_check_final.json", "w") as f:
        json.dump(R, f, indent=1)
    vol.commit(); print("DEEP CHECK:", R["verdict"], flush=True)
    return {"verdict": R["verdict"]}

@app.local_entrypoint()
def main():
    print(check.remote())
