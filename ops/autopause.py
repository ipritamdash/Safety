#!/usr/bin/env python3
"""autopause.py — pause the Jarvis GPU once it is CONFIRMED idle. Fails safe, never eager.

WHY THIS EXISTS, AND WHY IT IS PARANOID. An earlier watcher in this project did:

    if ! ssh <box> "tmux has-session -t ranksweep"; then jl pause; fi

which is true when the session is gone OR WHEN SSH ITSELF FAILS. One flaky connection was read
as "the run finished", and it paused the box roughly two minutes into a rank sweep -- killing the
run and wiping /workspace (only /home survives a pause). The lesson is not "add a retry": it is
that an idleness check must PROVE idleness, and anything it cannot prove must mean "do nothing".

THE RULES, each one closing a way the previous version was wrong:
  1. Idleness must be POSITIVELY OBSERVED. Unreachable, ambiguous, or malformed output resets
     the counter. Silence is never evidence.
  2. THREE independent signals must agree: GPU utilisation below threshold, no training process,
     and no live tmux session. Any one alone is a false-positive generator -- utilisation dips
     between epochs, and a process can exist while the GPU is idle.
  3. It must hold for N CONSECUTIVE polls. A single reading cannot pause anything. Evaluation
     between epochs can idle the GPU for a minute at a time.
  4. It refuses to pause an instance it did not verify is Running.
  5. --dry-run prints the decision without acting, so the logic can be checked against a live
     box before it is trusted with one.

Usage:
  python3 ops/autopause.py --instance 466280                 # arm it
  python3 ops/autopause.py --instance 466280 --dry-run       # observe only
  python3 ops/autopause.py --instance 466280 --confirmations 10 --interval 120
"""
import argparse
import re
import subprocess
import sys
import time

GPU_IDLE_PCT = 5           # below this counts as idle; evaluation phases can sit near zero
# Any process whose death would be a loss. DECODE jobs belong here as much as training ones:
# a full test-clean decode runs for hours with the GPU dipping between shards, and pausing
# through one throws away the same wall-clock a killed epoch would. Omitting them was a live
# hazard the moment a decode ran outside tmux.
TRAIN_PROC = (r"train_(sft|lora|e2e)\.py|run_ranksweep"
              r"|decode_p400_box\.py|paired400|full_decode|engine_serve")


def sh(cmd, timeout=25):
    """Run a command. Returns (ok, stdout). ok=False means UNKNOWN, never 'idle'."""
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, p.stdout.strip()
    except Exception:
        return False, ""


def instance_ip(instance):
    ok, out = sh(f"jl get {instance}")
    if not ok:
        return None, None
    state = "Running" if re.search(r"Status\s+Running", out) else "NotRunning"
    m = re.search(r"root@(\d+\.\d+\.\d+\.\d+)", out)
    return state, (m.group(1) if m else None)


def observe(ip):
    """Return (verdict, detail). verdict is 'idle', 'busy', or 'unknown'.

    'unknown' is a first-class outcome, not an error to be smoothed over: it is what a flaky
    SSH produces, and treating it as 'idle' is exactly the bug this file exists to prevent.
    """
    ok, util = sh(f"ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no root@{ip} "
                  f"'nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits'")
    if not ok or not re.fullmatch(r"\d+", util.strip() or "x"):
        return "unknown", f"gpu query failed or unparseable: {util!r}"
    gpu = int(util.strip())

    ok, procs = sh(f"ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no root@{ip} "
                   f"'ps -eo args | grep -Ec \"{TRAIN_PROC}\" || true'")
    if not ok or not procs.strip().isdigit():
        return "unknown", "process query failed"
    n_proc = int(procs.strip())

    ok, tm = sh(f"ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no root@{ip} "
                f"'tmux ls 2>/dev/null | wc -l'")
    if not ok or not tm.strip().isdigit():
        return "unknown", "tmux query failed"
    n_tmux = int(tm.strip())

    detail = f"gpu={gpu}% procs={n_proc} tmux={n_tmux}"
    if gpu < GPU_IDLE_PCT and n_proc == 0 and n_tmux == 0:
        return "idle", detail
    return "busy", detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--interval", type=int, default=60, help="seconds between polls")
    ap.add_argument("--confirmations", type=int, default=5,
                    help="consecutive idle observations required before pausing")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    streak = 0
    print(f"[autopause] instance {a.instance}: need {a.confirmations} consecutive idle "
          f"observations at {a.interval}s intervals. Unknown resets the streak.", flush=True)
    while True:
        state, ip = instance_ip(a.instance)
        if state is None:
            print("[autopause] jl unreachable -> UNKNOWN, streak reset", flush=True)
            streak = 0
        elif state != "Running":
            print(f"[autopause] instance is {state}; nothing to do. Exiting.", flush=True)
            return 0
        elif not ip:
            print("[autopause] no IP in jl output -> UNKNOWN, streak reset", flush=True)
            streak = 0
        else:
            verdict, detail = observe(ip)
            if verdict == "idle":
                streak += 1
                print(f"[autopause] idle {streak}/{a.confirmations}  ({detail})", flush=True)
            else:
                if streak:
                    print(f"[autopause] {verdict} ({detail}) -> streak reset", flush=True)
                streak = 0

        if streak >= a.confirmations:
            mins = a.confirmations * a.interval / 60
            print(f"[autopause] CONFIRMED idle for ~{mins:.0f} min across {a.confirmations} "
                  f"independent checks.", flush=True)
            if a.dry_run:
                print("[autopause] --dry-run: would pause now, not pausing.", flush=True)
                return 0
            ok, out = sh(f"echo y | jl pause {a.instance}")
            print(f"[autopause] pause {'OK' if ok else 'FAILED'}: {out}", flush=True)
            return 0 if ok else 1
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
