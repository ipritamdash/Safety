"""hashcheck.py — server-side sha256 of files on the qwen-sdar-data volume.

WHY. 2026-08-10: three independent transfer corruptions in one day (tap8 features, the
tap13 dev re-download, a re-uploaded 100h shard) — the laptop relay link is flaky, and
`modal volume put` does not verify content. This makes post-transfer verification a $0.01
CPU call on the volume itself instead of a multi-GB re-download.

Run:  MODAL_PROFILE=<p> modal run modal_apps/hashcheck.py --files f1,f2,...
Prints "<sha256>  <file>" per file ("MISSING" if absent) — compare against
ops/stage_manifest.json locally.
"""
import modal

app = modal.App("qwen-sdar-hashcheck")
vol = modal.Volume.from_name("qwen-sdar-data")
img = modal.Image.debian_slim(python_version="3.11")


@app.function(image=img, volumes={"/data": vol}, timeout=1800, memory=4096)
def hash_files(files: list) -> dict:
    import hashlib, os
    out = {}
    for f in files:
        p = f"/data/{f}"
        if not os.path.exists(p):
            out[f] = "MISSING"
            continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        out[f] = h.hexdigest()
        print(f"{out[f]}  {f}", flush=True)
    return out


@app.local_entrypoint()
def main(files: str):
    r = hash_files.remote([x.strip() for x in files.split(",") if x.strip()])
    for k, v in r.items():
        print(f"{v}  {k}")
