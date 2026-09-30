#!/usr/bin/env python3
"""account.py — budget-aware account selection and failover.

THE PROBLEM. Three Modal accounts hold roughly $30 / $30 / $30, and the full chain costs about
$67-70. So the run WILL cross an account boundary, and a naive switch breaks it: the credentials
are the easy half, but the next stage also needs the PREVIOUS stage's checkpoints, and those live
on the old account's volume. Switching without moving them fails at `init_from`, after the
upstream stage has already been paid for.

WHAT THIS DOES
  --budget            headroom per account (allotment minus measured spend)
  --pick N            first account in the chain with >= $N headroom (exit 1 if none)
  --failover STAGE    move the artifacts STAGE needs onto the chosen account, and verify

Modal exposes SPEND, not remaining credit, so headroom = ALLOTMENT - spend and the allotments
below are declared, not discovered. They are the one number here that is not measured; if a
balance is different from what is recorded, edit ALLOTMENTS rather than trusting this blindly.

Usage:
  python3 ops/account.py --budget
  python3 ops/account.py --pick 27
  python3 ops/account.py --failover p2 --to MODAL_PROFILE_C --from ipritamdash
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

# Declared balances (USD). NOT discovered -- Modal reports spend, not remaining credit.
# Order = failover priority.
# Failover order. Modal reports SPEND, not remaining credit, so headroom = ALLOTMENT - spend
# and these allotments are DECLARED, not discovered. If a real balance differs, edit here.
ALLOTMENTS = [
    ("MODAL_PROFILE_C", 30.0),   # p3 runs here
    ("MODAL_PROFILE_D",      30.0),   # added 2026-07-31; next in line
    ("ipritamdash",      30.0),   # p1/p2 ran here; mostly spent
    ("MODAL_PROFILE_B",     30.0),   # mostly spent; fragments suit p4 decodes ($2.12 each)
]
VOLUME = "qwen-sdar-data"

# What each stage must find on the volume before it can start. Data files are on every account
# already; these are the CHECKPOINTS produced upstream, which do not move by themselves.
STAGE_ARTIFACTS = {
    "p1":  [],
    "p1b": ["ctc_p1_g30h_s1_ep40.pt"],
    "p2":  ["ctc_p1_g30h_s1_ep40.pt"],
    # p3/p4 need the adapter p3 ACTUALLY TRAINS AGAINST -- ep21, the FINAL SFT epoch. It used to
    # say `_best.pt`, which is stage 2's dev-CE ARGMIN (ep16) and a DIFFERENT model. A failover
    # would then have moved a checkpoint p3 does not use, and on the current account
    # `ctc_p2_sft30h_conv_best.pt` does not even exist -- so the planned mid-run switch would
    # have left p3 unable to resume. Verified against the running job's config:
    # p3_lora30h_conv.run_config.adapter_ckpt == "/data/ctc_p2_sft30h_conv_ep21.pt".
    "p3":  ["ctc_p2_sft30h_conv_ep21.pt"],
    "p4":  ["ctc_p2_sft30h_conv_ep21.pt"],   # plus p3 candidates, added by --cands
}


def modal(profile, args, timeout=7200):
    env = dict(os.environ, MODAL_PROFILE=profile)
    try:
        p = subprocess.run(["modal"] + args, env=env, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s"


PROJECT_START = "2026-07-01"      # earlier than any spend on these accounts


def spend(profile):
    """TOTAL measured spend, not just today. Returns -1 if unavailable -- never treated as zero.

    THE BUG THIS FIXES. This read only `--for today`, so at the day rollover every account's
    spend appeared to reset: MODAL_PROFILE_B went from $20.02 to $0.00 and its headroom jumped from
    $9.98 to $30. The budget gate would then have authorised a stage the account could not pay
    for -- and the error ran in the direction that SPENDS, which is the worst direction.

    Modal splits this: `--start <date>` returns only COMPLETED daily intervals and EXCLUDES the
    current partial day, which `--for today` covers. Verified on ipritamdash: --start gave
    $3.6255 (the Jul-30 interval) and --for today gave $0.8416; the real total is $4.4671.
    Both windows are therefore required, and summing them is not double counting.
    """
    total = 0.0
    got_any = False
    for args in (["billing", "report", "--start", PROJECT_START],
                 ["billing", "report", "--for", "today"]):
        rc, out = modal(profile, args, timeout=600)
        if rc != 0:
            continue
        got_any = True
        total += sum(float(x) for x in re.findall(r"\b\d+\.\d{6,}\b", out))
    return total if got_any else -1.0


def budget():
    rows = []
    for prof, allot in ALLOTMENTS:
        sp = spend(prof)
        head = (allot - sp) if sp >= 0 else None
        rows.append((prof, allot, sp, head))
    print(f"  {'account':20s} {'allotted':>9s} {'spent':>9s} {'headroom':>9s}")
    for prof, allot, sp, head in rows:
        sps = f"${sp:.2f}" if sp >= 0 else "unknown"
        hs = f"${head:.2f}" if head is not None else "UNKNOWN"
        print(f"  {prof:20s} {'$%.2f' % allot:>9s} {sps:>9s} {hs:>9s}")
    return rows


def pick(need):
    for prof, allot, sp, head in budget():
        if head is not None and head >= need:
            print(f"\n  PICK: {prof} (headroom ${head:.2f} >= ${need:.2f})")
            return prof
    print(f"\n  NO ACCOUNT has ${need:.2f} headroom. Do not launch; split the work or top up.")
    return None


def transfer(src, dst, names):
    """Copy artifacts between accounts via a local temp dir, verifying presence on both ends."""
    rc, listing = modal(src, ["volume", "ls", VOLUME], timeout=600)
    missing = [n for n in names if n not in listing]
    if missing:
        print(f"  ABORT: {missing} not on source {src}")
        return False
    rc, dst_listing = modal(dst, ["volume", "list"], timeout=300)
    if VOLUME not in dst_listing:
        modal(dst, ["volume", "create", VOLUME], timeout=300)
    ok = True
    with tempfile.TemporaryDirectory() as td:
        for n in names:
            rc, dl = modal(dst, ["volume", "ls", VOLUME], timeout=300)
            if n in dl:
                print(f"  skip (already on {dst}): {n}")
                continue
            local = os.path.join(td, n)
            rc, out = modal(src, ["volume", "get", "--force", VOLUME, n, local])
            if rc != 0 or not os.path.exists(local):
                print(f"  FAILED download {n}: {out.strip()[-200:]}"); ok = False; continue
            rc, out = modal(dst, ["volume", "put", VOLUME, local, n])
            if rc != 0:
                print(f"  FAILED upload {n}: {out.strip()[-200:]}"); ok = False; continue
            print(f"  moved {n} ({os.path.getsize(local)/2**20:.1f} MiB)")
    rc, dl = modal(dst, ["volume", "ls", VOLUME], timeout=600)
    still = [n for n in names if n not in dl]
    if still:
        print(f"  VERIFY FAILED: {still} not on {dst}")
        return False
    print(f"  VERIFY OK: all {len(names)} artifact(s) present on {dst}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", action="store_true")
    ap.add_argument("--pick", type=float)
    ap.add_argument("--failover", choices=sorted(STAGE_ARTIFACTS))
    ap.add_argument("--to")
    ap.add_argument("--from", dest="src")
    ap.add_argument("--cands", default="", help="p4 only: extra cand epochs to move, e.g. 6,10,14")
    ap.add_argument("--adapter", default="",
                    help="mid-run failover: the adapter checkpoint the running stage trains "
                         "against. It must travel with the resume state or the relaunch dies at "
                         "load. If omitted, any ctc_p2_sft30h_*_ep<N>.pt on the source is moved.")
    ap.add_argument("--resume-tag", default="",
                    help="MID-RUN failover: move a running stage's resume state to another "
                         "account so it can continue instead of restarting from zero")
    a = ap.parse_args()

    # `resume_tag` MUST be in this guard. It was not, so `--resume-tag ...` fell into the
    # default branch, printed the budget table, and returned 0 -- a silent no-op that LOOKS like
    # a successful transfer. Caught only because the destination volume was checked afterwards.
    # Exit code 0 on a failover that moved nothing is the worst possible failure mode here.
    if a.budget or (not a.pick and not a.failover and not a.resume_tag):
        budget(); return
    if a.pick:
        sys.exit(0 if pick(a.pick) else 1)
    if a.resume_tag:
        # MID-RUN FAILOVER. Different from --failover, which moves a FINISHED stage's outputs
        # so the NEXT stage can start. This moves a RUNNING stage's own resume state so the
        # SAME stage can continue on another account.
        # ctc_<tag>.pt is the resume checkpoint (stage_ctc.py:408, loaded at :411). Without it
        # a relaunch silently starts from epoch 0 and re-spends the entire stage -- which is the
        # expensive failure this exists to prevent.
        if not a.to or not a.src:
            print("  --resume-tag requires --from and --to"); sys.exit(1)
        rc, listing = modal(a.src, ["volume", "ls", VOLUME], timeout=600)
        # TWO NAMING CONVENTIONS EXIST, and assuming one silently breaks the other.
        #   stage_ctc.py (p1/p2): ctc_<tag>.pt, ctc_<tag>_ep<N>.pt, ctc_<tag>_best.pt
        #   stair_ab.py  (p3):    <tag>.pt,     <tag>_cand<N>.pt,   <tag>_best.pt
        # This used to hardcode the ctc_ prefix and the _ep pattern, so a p3 failover looked for
        # ctc_p3_lora30h_conv.pt (does not exist -> transfer aborts) and would have stranded
        # every <tag>_cand<N>.pt -- the retained per-epoch checkpoints that are the ENTIRE point
        # of keep_all=True and the only things p4 can decode. Match whatever is really there.
        names = [n for n in (f"ctc_{a.resume_tag}.pt", f"{a.resume_tag}.pt") if n in listing]
        for pat in (rf"ctc_{a.resume_tag}_ep\d+\.pt", rf"{a.resume_tag}_cand\d+\.pt"):
            names += sorted(set(re.findall(pat, listing)))
        names += [n for n in (f"ctc_{a.resume_tag}_best.pt", f"{a.resume_tag}_best.pt")
                  if n in listing]
        # THE ADAPTER MUST TRAVEL TOO. p3 reloads adapter_ckpt from scratch on every start
        # (stair_ab.py:146-153); it is not inside the resume checkpoint. Without it the relaunch
        # dies at load on the new account, after the transfer has already been declared a success.
        # Read the path from the resume checkpoint itself rather than hardcoding it, so this stays
        # correct if the adapter ever changes.
        if a.adapter:
            names.append(os.path.basename(a.adapter))
        else:
            for cand in sorted(set(re.findall(r"ctc_p2_sft30h_\w+_ep\d+\.pt", listing))):
                names.append(cand)
        names = list(dict.fromkeys(names))          # de-dup, preserve order
        if not names:
            print(f"  ABORT: nothing on {a.src} matches tag '{a.resume_tag}' in either naming "
                  f"convention. Refusing to report a successful transfer of zero files.")
            sys.exit(1)
        print(f"  MID-RUN failover of '{a.resume_tag}': {len(names)} file(s) "
              f"{a.src} -> {a.to}")
        okk = transfer(a.src, a.to, names)
        if okk:
            print(f"\n  NEXT: verify, then relaunch the SAME tag on {a.to} with --resume:")
            print(f"    python3 ops/preflight.py <stage> --profile {a.to} --resume")
            print(f"    SDAR_GPU=$SDAR_GPU MODAL_PROFILE={a.to} modal run --detach <entrypoint>")
            print(f"  WARNING: do NOT change `epochs` on the relaunch. It is not in _MUST_MATCH,")
            print(f"  so a different value stretches the cosine schedule and jumps the LR.")
        sys.exit(0 if okk else 1)

    if a.failover:
        if not a.to or not a.src:
            print("  --failover requires --from and --to"); sys.exit(1)
        names = list(STAGE_ARTIFACTS[a.failover])
        if a.failover == "p4" and a.cands:
            names += [f"p3_lora30h_conv_cand{c.strip()}.pt" for c in a.cands.split(",") if c.strip()]
        if not names:
            print(f"  stage {a.failover} needs no upstream checkpoints; only the data files, "
                  f"which every provisioned account already has.")
            sys.exit(0)
        print(f"  moving {len(names)} artifact(s) {a.src} -> {a.to} for stage {a.failover}")
        sys.exit(0 if transfer(a.src, a.to, names) else 1)


if __name__ == "__main__":
    main()
