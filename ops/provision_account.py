#!/usr/bin/env python3
"""provision_account.py — make a Modal account run-ready, verifiably.

WHY THIS EXISTS AS A SCRIPT. The first attempt was a shell one-liner with `>/dev/null 2>&1`,
which reported "FAIL" twelve times and hid the one fact that mattered: the volume did not exist
(`modal volume put` does NOT auto-create it). A failure log that cannot tell you WHY is worse
than no log. Everything here captures stderr and prints it.

WHAT "READY" MEANS -- all four, verified by re-listing the account, never by trusting an exit code:
  1. volume `qwen-sdar-data` exists
  2. the four feats100h shards are present
  3. dev_clean_feats.pt and dev_split_100h.json are present
  4. a `wandb` secret exists (stage_ctc/stair_ab request it by name; a missing secret is NOT a
     soft failure -- Modal raises NotFoundError at function hydration and every job dies at launch)

IDEMPOTENT: files already present are skipped, so re-running after a partial transfer costs
nothing. Safe to run repeatedly.

Usage:
  python3 ops/provision_account.py <profile> [<profile> ...]
  python3 ops/provision_account.py --verify-only <profile> ...
"""
import argparse
import os
import subprocess
import sys

SHARDS = [f"feats100h_shard{i}.pt" for i in range(4)]
LOCAL_SHARD_DIR = ("/private/tmp/claude-502/-Users-prita-Desktop-diffusion-asr/"
                   "70d691fb-5847-4abb-92d5-db297eb69ea7/scratchpad/shards")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# name -> local source path
FILES = {f: os.path.join(LOCAL_SHARD_DIR, f) for f in SHARDS}
FILES["dev_split_100h.json"] = os.path.join(LOCAL_SHARD_DIR, "dev_split_100h.json")
FILES["dev_clean_feats.pt"] = os.path.join(REPO, "artifacts", "native_ckpts", "dev_clean_feats.pt")
VOLUME = "qwen-sdar-data"
WANDB_KEY_ENV = "WANDB_API_KEY"


def run(profile, args, timeout=7200):
    """Run a modal command for `profile`. Returns (rc, stdout+stderr). Never hides stderr."""
    env = dict(os.environ, MODAL_PROFILE=profile)
    try:
        p = subprocess.run(["modal"] + args, env=env, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s"


def remote_listing(profile):
    rc, out = run(profile, ["volume", "ls", VOLUME], timeout=300)
    return out if rc == 0 else ""


def verify(profile):
    """Re-list the account and check every requirement. Returns (ready: bool, detail: dict)."""
    rc, vols = run(profile, ["volume", "list"], timeout=300)
    has_vol = VOLUME in vols
    listing = remote_listing(profile) if has_vol else ""
    present = {name: (name in listing) for name in FILES}
    rc, secs = run(profile, ["secret", "list"], timeout=300)
    has_secret = "wandb" in secs
    ready = has_vol and all(present.values()) and has_secret
    return ready, {"volume": has_vol, "files": present, "wandb_secret": has_secret}


def provision(profile, retries=3):
    print(f"\n=== {profile} ===", flush=True)
    for src in FILES.values():
        if not os.path.exists(src):
            print(f"  ABORT: local source missing: {src}", flush=True)
            return False
    rc, vols = run(profile, ["volume", "list"], timeout=300)
    if VOLUME not in vols:
        rc, out = run(profile, ["volume", "create", VOLUME], timeout=300)
        print(f"  create volume rc={rc} {out.strip()[:120]}", flush=True)

    listing = remote_listing(profile)
    for name, src in FILES.items():
        if name in listing:
            print(f"  skip (already present) {name}", flush=True)
            continue
        gib = os.path.getsize(src) / 2**30
        for attempt in range(1, retries + 1):
            rc, out = run(profile, ["volume", "put", VOLUME, src, name])
            if rc == 0:
                print(f"  uploaded {name} ({gib:.2f} GiB)", flush=True)
                break
            print(f"  attempt {attempt}/{retries} FAILED {name} rc={rc}: "
                  f"{out.strip()[-300:]}", flush=True)
        else:
            print(f"  GIVING UP on {name}", flush=True)

    rc, secs = run(profile, ["secret", "list"], timeout=300)
    if "wandb" not in secs:
        key = os.environ.get(WANDB_KEY_ENV, "")
        if not key:
            print(f"  WARNING: {WANDB_KEY_ENV} not set, cannot create the wandb secret. "
                  f"Every training job on this account will die at hydration.", flush=True)
        else:
            rc, out = run(profile, ["secret", "create", "wandb", f"{WANDB_KEY_ENV}={key}"],
                          timeout=300)
            print(f"  wandb secret rc={rc}", flush=True)
    else:
        print("  wandb secret already present", flush=True)

    ready, detail = verify(profile)
    print(f"  VERIFY -> {'READY' if ready else 'INCOMPLETE'}  {detail}", flush=True)
    return ready


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="+")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    results = {}
    for prof in a.profiles:
        if a.verify_only:
            ready, detail = verify(prof)
            print(f"  {prof:20s} {'READY' if ready else 'INCOMPLETE'}  {detail}", flush=True)
            results[prof] = ready
        else:
            results[prof] = provision(prof)
    print("\n=== SUMMARY ===")
    for k, v in results.items():
        print(f"  {k:20s} {'READY' if v else 'INCOMPLETE'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
