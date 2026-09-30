#!/usr/bin/env python3
"""Account-migration staging with checksum verification — the sanctioned way to move the
campaign between Modal workspaces (G6/G7 discipline, 2026-08-10).

WHY. During the b32 campaign the project migrated accounts four times (calmhilo capped
mid-Step-3, suh110104 capped at clip 2700/2703, ...). Each migration was hand-rolled:
download, upload, hope nothing was stale. This script makes a shift one command with the
inventory verified end-to-end:

  python3 ops/stage.py --to <profile> --set screens          # stage the screen fileset
  python3 ops/stage.py --to <profile> --set screens --check  # verify only, no transfer

Filesets are declared with sha256 of the KNOWN-GOOD copy recorded on first staging
(ops/stage_manifest.json). A file already present on the target with a matching hash is
skipped; a mismatched hash is REPLACED (stale-copy protection); sources are tried in
order (capped accounts still serve volume READS).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO, "ops", "stage_manifest.json")
SCRATCH = os.environ.get("STAGE_SCRATCH", "/tmp/stage_cache")

# fileset -> [(remote_path, [source_profiles in priority order])]
FILESETS = {
    "screens": [
        ("feats100h_shard0.pt", ["suh110104", "calmhilo", "nisuhani567"]),
        ("feats100h_shard1.pt", ["suh110104", "calmhilo", "nisuhani567"]),
        ("feats100h_shard2.pt", ["suh110104", "calmhilo", "nisuhani567"]),
        ("feats100h_shard3.pt", ["suh110104", "calmhilo", "nisuhani567"]),
        ("dev_split_100h.json", ["suh110104", "calmhilo", "nisuhani567"]),
        ("dev_clean_feats.pt", ["suh110104", "gpthigpt", "nisuhani567", "ipritamdash"]),
        ("ctc_p2_sft30h_conv_ep21.pt", ["suh110104", "nisuhani567", "ipritamdash"]),
    ],
    "eval": [
        ("dev_clean_feats.pt", ["suh110104", "gpthigpt", "nisuhani567"]),
        ("test_clean_feats.pt", ["ipritamdash", "newacct"]),
    ],
}
VOL = "qwen-sdar-data"


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def sha256(path, blocksize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(blocksize), b""):
            h.update(chunk)
    return h.hexdigest()


def vol_get(profile, remote, local):
    r = sh(f"MODAL_PROFILE={profile} modal volume get {VOL} {remote} {local} --force")
    return r.returncode == 0 and os.path.exists(local)


def vol_put(profile, local, remote):
    r = sh(f"MODAL_PROFILE={profile} modal volume put {VOL} {local} {remote} --force")
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="target Modal profile")
    ap.add_argument("--set", dest="fileset", required=True, choices=sorted(FILESETS))
    ap.add_argument("--check", action="store_true", help="verify only, transfer nothing")
    a = ap.parse_args()
    os.makedirs(SCRATCH, exist_ok=True)
    manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    failures = []
    for remote, sources in FILESETS[a.fileset]:
        cache = os.path.join(SCRATCH, os.path.basename(remote))
        # 1. obtain a known-good local copy (cache hit must match manifest if recorded)
        want = manifest.get(remote)
        if not (os.path.exists(cache) and want and sha256(cache) == want):
            got = False
            for src in sources:
                if vol_get(src, remote, cache):
                    got = True
                    print(f"[stage] {remote}: fetched from {src}")
                    break
            if not got:
                failures.append(f"{remote}: no source served it")
                continue
        digest = sha256(cache)
        if want and digest != want:
            failures.append(f"{remote}: hash CHANGED vs manifest — investigate before use")
            continue
        if not want:
            manifest[remote] = digest
            print(f"[stage] {remote}: recorded sha256 {digest[:12]}…")
        # 2. target state
        probe = os.path.join(SCRATCH, "probe_" + os.path.basename(remote))
        target_has = vol_get(a.to, remote, probe)
        target_ok = target_has and sha256(probe) == digest
        if target_has:
            os.remove(probe)
        if target_ok:
            print(f"[stage] {remote}: target {a.to} already correct — skip")
            continue
        if a.check:
            failures.append(f"{remote}: target {'STALE' if target_has else 'MISSING'}")
            continue
        if not vol_put(a.to, cache, remote):
            failures.append(f"{remote}: upload to {a.to} failed")
            continue
        print(f"[stage] {remote}: {'replaced stale copy' if target_has else 'uploaded'}"
              f" on {a.to}")
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    if failures:
        print("\n[stage] FAILURES:")
        for x in failures:
            print("  -", x)
        sys.exit(1)
    print(f"\n[stage] fileset '{a.fileset}' verified complete on {a.to}")


if __name__ == "__main__":
    main()
