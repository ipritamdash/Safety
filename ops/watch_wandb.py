#!/usr/bin/env python3
"""watch_wandb.py — poll a run's W&B curve and emit a line only when something CHANGES or LOOKS WRONG.

WHY NOT JUST WATCH THE VOLUME. A file-presence monitor tells you a stage is alive, not that it is
healthy. A run can write checkpoints happily while its loss diverges, its gradients go non-finite,
or its clip pins at 1.0 -- none of which show up as a missing file. This reads the actual curve.

WHAT IT ALERTS ON (each is a real failure mode seen in this project):
  nonfinite_steps > 0     NaN gradients occurred; steps were skipped and the model may be poisoned
  train_loss rising 3x    genuine divergence, as opposed to the normal epoch-to-epoch scatter
  clip pinned at 1.0      after epoch 3, means clipping never decayed -- p1 went 0.99 -> 0.01,
                          p2 1.00 -> 0.665, so a flat 1.0 late is off-pattern
  no new epoch in 2 polls the run is stalled or dead even though a container may still be up

WHAT IT DELIBERATELY DOES NOT ALERT ON: dev_ce moving around. That metric was measured at
Spearman -1.00 against real WER on exactly these LoRA candidates -- it ranked the 5.43% model
LAST of three. Alerting on it would generate false alarms in both directions. It is printed for
context only.

  python3 ops/watch_wandb.py p3_lora30h_conv --interval 600
"""
import argparse
import os
import sys
import time

ENTITY_PROJECT = "diffusion-asr/diffusion"


def fetch(run_name):
    import wandb
    api = wandb.Api()
    r = api.run(f"{ENTITY_PROJECT}/{run_name}")
    keys = ["epoch", "dev_ce", "train_loss", "clip_hit_rate", "grad_norm_mean", "nonfinite_steps",
            "_runtime"]
    h = [x for x in r.history(keys=keys, pandas=False) if x.get("train_loss") is not None]
    return r.state, h


def epoch_secs(h):
    """Median measured epoch duration, or None with fewer than 2 epochs.

    The stall threshold MUST derive from this, not from a fixed poll count. p3 runs 54.6
    min/epoch while the old threshold was 2 polls x 900s = 30 min, so it fired a false STALL
    every single epoch. An alert that cries wolf every epoch trains the reader to ignore the
    one that matters -- that is worse than no monitor at all.
    """
    rt = [x.get("_runtime") for x in h if x.get("_runtime") is not None]
    if len(rt) < 2:
        return None
    d = sorted(rt[i + 1] - rt[i] for i in range(len(rt) - 1))
    return d[len(d) // 2]


def assess(h):
    """Return (list_of_alerts, one_line_summary)."""
    alerts = []
    if not h:
        return alerts, "no epochs logged yet"
    last = h[-1]
    n = len(h)
    nf = last.get("nonfinite_steps") or 0
    if nf:
        alerts.append(f"nonfinite_steps={nf} -- NaN gradients occurred")
    if n >= 4:
        tl = [x.get("train_loss") for x in h[-4:]]
        if all(tl[i] < tl[i + 1] for i in range(3)):
            alerts.append(f"train_loss rising 3 epochs straight: {[round(t,4) for t in tl]}")
    if n >= 4:
        ch = last.get("clip_hit_rate")
        if ch is not None and ch >= 0.999:
            alerts.append(f"clip_hit_rate still 1.0 at epoch {n} -- never decayed (p1 hit 0.01, p2 0.665)")
    s = (f"ep{int(last.get('epoch', n))}: train={last.get('train_loss', 0):.4f} "
         f"devCE={last.get('dev_ce', 0):.4f} clip={last.get('clip_hit_rate', 0):.3f} "
         f"gnorm={last.get('grad_norm_mean', 0):.2f} nonfin={nf}")
    return alerts, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    last_n, last_change = -1, time.time()
    said_crashed = False        # report the stale-state caveat ONCE, not every poll
    while True:
        try:
            state, h = fetch(a.run)
        except Exception as e:
            print(f"[watch] W&B unreachable: {type(e).__name__}", flush=True)
            if a.once:
                return
            time.sleep(a.interval)
            continue
        alerts, summary = assess(h)
        n = len(h)
        es = epoch_secs(h)
        if n != last_n:
            rate = f" | {es/60:.1f} min/epoch" if es else ""
            print(f"[watch] {a.run} {state} | {n} epochs{rate} | {summary}", flush=True)
            last_n, last_change = n, time.time()
        else:
            # Threshold = 2x the MEASURED epoch duration, so it scales with the run instead of
            # with the poll interval. Before 2 epochs are logged there is no measurement, so
            # fall back to a deliberately generous 2h -- a wrong "all clear" beats a false alarm.
            waited = time.time() - last_change
            limit = 2 * es if es else 7200
            if waited > limit:
                print(f"[watch] STALL: {waited/60:.0f} min since a new epoch, limit "
                      f"{limit/60:.0f} min ({state}) | {summary}", flush=True)
                last_change = time.time()
        for al in alerts:
            print(f"[watch] ALERT {a.run}: {al}", flush=True)
        if state == "crashed" and not said_crashed:
            said_crashed = True
            # DO NOT STOP ON `crashed`. This code never calls wandb.finish(), so the state is
            # unreliable in BOTH directions: a clean exit reads as crashed, and after a resume
            # (`wandb.init(id=tag, resume="allow")`) the record keeps the OLD state until the
            # first metric of the new run lands -- up to a full epoch later. Stopping here means
            # the watch dies exactly when a resumed run is healthiest. Container liveness is the
            # ground truth; this reports and keeps watching.
            print("[watch] state reads `crashed` -- NOT treated as failure for this code "
                  "(no wandb.finish(); also stale across a resume). Continuing; confirm via "
                  "container liveness or the volume's result file.", flush=True)
        elif state in ("finished", "failed"):
            # Only these two end the watch. `crashed` is handled above and deliberately does NOT,
            # because this code never calls wandb.finish() -- see the comment there.
            print(f"[watch] run {state} -- stopping watch", flush=True)
            return
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
