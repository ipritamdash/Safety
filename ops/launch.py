#!/usr/bin/env python3
"""The ONLY sanctioned way to launch Modal work. Exists because of a real loss.

2026-08-05: four L3 screen arms were launched with `modal run` (no --detach). The moment
the local client exited, Modal tore down the ephemeral app and killed all four mid-decode.
~2 hours of wall clock and duplicated GPU work, caught only by a stalled progress check.
The same failure class had already killed two box-side decodes (the stable-host rule).

This wrapper makes the flag structurally impossible to forget: it always injects --detach,
prints the app URL, and refuses to run anything that is not a `modal run` target.

Usage:
  python3 ops/launch.py <profile> <gpu|-> modal_apps/<file>.py::<entrypoint> [--flag value ...]
Example:
  python3 ops/launch.py ipritamdash A10G modal_apps/stage_ctc.py::p2_sft --cold
"""
import os
import subprocess
import sys


def main():
    if len(sys.argv) < 4 or "::" not in sys.argv[3] or not sys.argv[3].startswith("modal_apps/"):
        print(__doc__)
        sys.exit(2)
    profile, gpu, target = sys.argv[1], sys.argv[2], sys.argv[3]
    env = dict(os.environ, MODAL_PROFILE=profile)
    # W&B: forward the key from the local keyfile (never from the repo) so Modal apps can
    # build their secret at deploy time. Absent file = wandb silently off, never a failure.
    _wbk = os.path.expanduser("~/.wandb_api_key")
    if os.path.exists(_wbk) and "WANDB_API_KEY" not in env:
        env["WANDB_API_KEY"] = open(_wbk).read().strip()
    if gpu != "-":
        env["SDAR_GPU"] = gpu
    cmd = ["modal", "run", "--detach", target] + sys.argv[4:]
    print(f"[launch] MODAL_PROFILE={profile} SDAR_GPU={env.get('SDAR_GPU', '(default)')} "
          f"{' '.join(cmd)}", flush=True)
    sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
