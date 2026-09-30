"""verify_account.py — is a Modal account ACTUALLY ready, or does it just look ready?

Run against any profile before trusting it with a real run:

    MODAL_PROFILE=<profile> python3 modal_apps/verify_account.py

Checks, in order of what would silently ruin a run:
  1. every required artifact is present on the volume
  2. dev_split_100h.json is BYTE-IDENTICAL to the reference account -- this file decides which
     clips are train vs dev, so a different split silently invalidates every comparison
  3. dev-clean carries speaker ids and spans enough speakers to select on (the stored file is
     SPEAKER-ORDERED, which is why the trainer stratifies rather than slicing)
  4. the wandb secret exists
It reports PASS/FAIL per item and exits non-zero on any failure, so it can gate a launch.
"""
import os, sys, io, json, hashlib
import modal

REF_DEV_SPLIT_SHA16 = "999accc5cc1519f3"      # verified identical on aryan-34680 + tachyeoncodes

REQUIRED = [
    ("feats100h_shard0.pt", "train features shard 0"),
    ("feats100h_shard1.pt", "train features shard 1"),
    ("feats100h_shard2.pt", "train features shard 2"),
    ("feats100h_shard3.pt", "train features shard 3"),
    ("dev_split_100h.json", "train/dev clip split"),
    ("test_clean_feats.pt", "test-clean features (final decode)"),
    ("dev_clean_feats.pt",  "dev-clean features (disjoint selection set)"),
]


def main():
    prof = os.environ.get("MODAL_PROFILE", "(default)")
    print(f"=== verifying Modal profile: {prof} ===\n")
    ok = True
    # A brand-new account has no volume at all. That is the single most likely state this
    # script will meet, so it must report it cleanly rather than raise -- an unhandled
    # traceback here is indistinguishable from the tool being broken.
    try:
        vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
        listing = {e.path for e in vol.iterdir("/")}
    except Exception as e:
        print(f"  FAIL  volume 'qwen-sdar-data' is not present on this account\n"
              f"        ({type(e).__name__}: {str(e)[:80]})\n"
              f"        -> run:  bash modal_apps/bootstrap_account.sh {prof}")
        print("\n=== NOT READY -- do not launch here ===")
        sys.exit(1)

    for name, why in REQUIRED:
        present = name in listing
        ok &= present
        print(f"  {'PASS' if present else 'FAIL'}  {name:24s} {why}")

    # 2. the split file must be byte-identical or nothing is comparable
    if "dev_split_100h.json" in listing:
        b = b"".join(vol.read_file("dev_split_100h.json"))
        h = hashlib.sha256(b).hexdigest()[:16]
        good = h == REF_DEV_SPLIT_SHA16
        ok &= good
        print(f"\n  {'PASS' if good else 'FAIL'}  dev_split sha256[:16] = {h} "
              f"(reference {REF_DEV_SPLIT_SHA16})")
        if not good:
            print("        -> a DIFFERENT split. Every train/dev comparison would be invalid.")

    # 3. dev-clean must carry speaker ids and span speakers
    if "dev_clean_feats.pt" in listing:
        import torch
        d = torch.load(io.BytesIO(b"".join(vol.read_file("dev_clean_feats.pt"))),
                       weights_only=False, map_location="cpu")
        spk = {c.get("spk") for c in d}
        good = None not in spk and len(spk) >= 25
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  dev-clean: {len(d)} clips, {len(spk)} speakers")
        first = {c.get("spk") for c in d[:128]}
        print(f"        note: first 128 clips span only {len(first)} speaker(s) -- the file is "
              f"SPEAKER-ORDERED, so the trainer must stratify (it does).")

    # 4. secret
    try:
        import subprocess
        out = subprocess.run(["modal", "secret", "list"], capture_output=True, text=True,
                             timeout=120, env=os.environ).stdout
        good = "wandb" in out
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  wandb secret present")
    except Exception as e:
        print(f"  WARN  could not list secrets: {e}")

    print("\n=== " + ("ACCOUNT READY" if ok else "NOT READY -- do not launch here") + " ===")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
