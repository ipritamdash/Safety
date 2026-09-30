"""hash_file.py — sha256 of a file on the shared volume (CPU-only, integrity checks).

Built for box-driver review finding 2 (2026-08-11): a box-side feats copy with intact
texts but corrupted feature tensors would pass every ref assert and silently corrupt a
verdict — the known laptop-link manifest-poisoning failure mode. Hash both sides, compare.

Run:  MODAL_PROFILE=<acct> modal run modal_apps/hash_file.py --path /data/dev_clean_feats.pt
"""
import modal

app = modal.App("qwen-sdar-hashfile")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(volumes={"/data": vol}, timeout=1800, memory=8192)
def hash_path(path: str):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@app.local_entrypoint()
def main(path: str):
    print(f"{hash_path.remote(path)}  {path}")
