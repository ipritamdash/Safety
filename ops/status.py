#!/usr/bin/env python3
"""status.py — where is the run, across every account? Stateless, so a disconnect costs nothing.

DESIGN RULE: this file reads NO local state. Not a run-log, not a pickle, not a conversation.
It asks Modal directly. That is deliberate -- if the laptop dies, the network drops, or the
session is lost, `python3 ops/status.py` still answers correctly from a cold start, because the
truth lives on Modal's side.

WHAT IT ANSWERS
  * is anything running right now, and on which account (a detached job keeps SPENDING with
    nobody watching -- that is the real risk of --detach, not job loss)
  * how much has been spent per account today
  * which stage artifacts exist, i.e. how far the chain actually got
  * what the next action is

Usage:
  python3 ops/status.py                 # all known accounts
  python3 ops/status.py --profiles ipritamdash
  python3 ops/status.py --watch 300     # re-poll every 300s until interrupted
"""
import argparse
import os
import re
import subprocess
import sys
import time

PROFILES = ["MODAL_PROFILE_C", "MODAL_PROFILE_D", "ipritamdash", "MODAL_PROFILE_B"]
VOLUME = "qwen-sdar-data"

# ordered chain: (label, filename fragment that proves it finished)
CHAIN = [
    ("p1  grounding",   "ctc_result_p1_g30h_s1.json"),
    ("p1b graft",       "ctc_result_p1b_graft_convstack.json"),
    ("p2  SFT",         "ctc_result_p2_sft30h_conv.json"),
    ("p3  LoRA",        "p3_lora30h_conv_result.json"),
    ("p4  screen",      "p4_dc_conv_cand"),
    ("p4  testclean",   "p4_testclean_conv_cand"),
]


def modal(profile, args, timeout=300):
    env = dict(os.environ, MODAL_PROFILE=profile)
    try:
        p = subprocess.run(["modal"] + args, env=env, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return 1, f"{type(e).__name__}: {e}"


def fetch_result(profile, name):
    """Download and parse a result JSON. None if absent or unparseable."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        dst = os.path.join(td, name)
        rc, _ = modal(profile, ["volume", "get", "--force", VOLUME, name, dst], timeout=600)
        if rc != 0 or not os.path.exists(dst):
            return None
        try:
            return json.load(open(dst))
        except Exception:
            return None


def report(profiles):
    print("=" * 78)
    print(f"RUN STATUS  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)
    any_running = False
    total = 0.0
    for prof in profiles:
        rc, cur = modal(prof, ["profile", "current"])
        if rc != 0:
            print(f"\n  {prof}: NOT REACHABLE ({cur.strip()[:80]})")
            continue
        rc, conts = modal(prof, ["container", "list"])
        running = re.findall(r"\bta-\w+", conts)
        rc, bill = modal(prof, ["billing", "report", "--for", "today"], timeout=600)
        spent = sum(float(x) for x in re.findall(r"\b\d+\.\d{6,}\b", bill)) if rc == 0 else -1
        total += max(spent, 0)
        rc, listing = modal(prof, ["volume", "ls", VOLUME])
        # VERIFY CONTENT, not just the filename. The training kill-gate writes the SAME
        # ctc_result_<tag>.json on abort -- {"tag","killed":True,"epoch","dev_ce"} -- so a
        # presence check reports a KILLED run as COMPLETE. conductor100h.py warns about exactly
        # this. Reporting a killed stage as done is worse than reporting nothing.
        done, suspect = [], []
        for lbl, frag in CHAIN:
            if frag not in listing:
                continue
            if not frag.endswith(".json"):      # p4 entries are filename prefixes, not results
                done.append(lbl); continue
            d = fetch_result(prof, frag)
            if d is None:
                suspect.append(f"{lbl} (unreadable)")
            elif d.get("killed"):
                suspect.append(f"{lbl} (KILLED at epoch {d.get('epoch')})")
            elif "skipped" not in d and "plateau" not in d:
                suspect.append(f"{lbl} (result lacks completion markers)")
            else:
                # GATES, read here rather than in a separate tool. status.py already fetches
                # these files, so a `gates.py` would be a fifth file re-doing the same download.
                # Consolidating beats adding: fewer files, one place that can drift.
                g = []
                if d.get("skipped", 0) != 0:
                    g.append(f"skipped={d['skipped']}")
                if d.get("nonfinite_steps", 0) != 0:
                    g.append(f"nonfinite={d['nonfinite_steps']}")
                pl = d.get("plateau") or {}
                if pl.get("stationary") is False:
                    g.append("NOT stationary")
                if g:
                    suspect.append(f"{lbl} GATES FAILED: {', '.join(g)}")
                else:
                    extra = []
                    if pl.get("mean") is not None:
                        extra.append(f"plateau {pl['mean']:.5f}")
                    if d.get("gain_drift_x") is not None:
                        extra.append(f"gain_drift {d['gain_drift_x']}x (champion 15.44x)")
                    if d.get("final_ce_ctc_ratio") is not None:
                        extra.append(f"CE:CTC {d['final_ce_ctc_ratio']:.2f}x")
                    done.append(f"{lbl}" + (f"  [{', '.join(extra)}]" if extra else ""))
        n_ckpt = len(re.findall(r"\S+\.pt", listing))
        flag = "  <-- RUNNING" if running else ""
        print(f"\n  {prof}{flag}")
        print(f"     containers running : {len(running)} {running[:3]}")
        print(f"     spent today        : ${spent:.2f}" if spent >= 0 else
              "     spent today        : unavailable")
        print(f"     checkpoints on vol : {n_ckpt}")
        print(f"     stages COMPLETE    : {done if done else 'none'}")
        if suspect:
            print(f"     *** NOT COMPLETE   : {suspect}  <-- do NOT build on these")
        any_running = any_running or bool(running)
    print("\n" + "-" * 78)
    print(f"  TOTAL SPENT TODAY across accounts: ${total:.2f}")
    if any_running:
        print("  A job is RUNNING. It is detached, so it survives this laptop -- and it keeps")
        print("  spending. Re-run this command any time to check; nothing is lost by disconnecting.")
    else:
        print("  Nothing is running. No money is being spent right now.")
    print("  Next action: run ops/preflight.py <stage> --profile <account> before launching.")
    print("=" * 78)
    return any_running


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="*", default=PROFILES)
    ap.add_argument("--watch", type=int, default=0,
                    help="re-poll every N seconds (>=60) until interrupted")
    a = ap.parse_args()
    if a.watch:
        interval = max(60, a.watch)
        try:
            while True:
                report(a.profiles)
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nstopped watching (nothing on Modal was affected)")
    else:
        report(a.profiles)


if __name__ == "__main__":
    main()
