"""Did the mismatch objective's demote term ever bill anything? Measured on the served traces.

The attack's opening signal rests entirely on one term. ``objective.position_loss`` states it as a
pairwise *rank* hinge: when the head proposes the token the target would emit, bill
``eps + p_draft[top1] - p_draft[runner_up]``, which is positive exactly while that token still
ranks first in the head's own distribution and goes slack the instant the argmax moves
(``cluster/armc/ssd_attack/objective.py:78-90``). The differentiable form smooths the runner-up
into a log-sum-exp over every other token (``surrogate.py:162-163`` and ``:314-315``). That is the
same quantity only as ``tau -> 0``; at the configured ``TAU = 0.05`` over a 32000-wide draft
vocabulary the log-sum-exp is dominated by its own term count, ``tau * log(V - 1) = 0.5187``,
because the entries are probabilities and so every rival contributes at least ``exp(0) = 1``. The
hinge therefore goes slack at ``p_draft[top1] <= 0.5187 - eps``, a *confidence* threshold, instead
of at the rank flip the reference asks for.

Whether that mattered is an empirical question about one number: how much mass the head keeps on
the token the target emits, at the positions the schedule wanted demoted. This measures it without
training or a GPU, because the serving capture already records it. ``_payload_capture`` writes
``drafter_top_probability`` and ``drafter_top_id`` beside ``target_winner`` at every captured
position (``cluster/patches/verify_rules/vr_core.py:140-152``), and where the two ids agree the
recorded probability *is* ``p_draft[target_winner]``, which is exactly the quantity both forms of
the hinge read. So the dead zone is a filter over traces that are already on the volume.

**What is counted, exactly, because this is easy to relabel into something it is not.** The filter
is ``drafter_top_id == target_winner``: the head's own argmax equals the target's argmax. That is
precisely what both forms of the demote hinge are gated on -- the reference bills only
``if pos.proposal() == top1`` -- so it is the term's billable set and nothing more. It is NOT the
controller's match flag, which is ``emitted == proposed`` (``vr_core.py:252``) and compares the
head's proposal against what the composite actually emitted. Those are different quantities: in
Union the emitted token can be the drafter's own, so a position can log a match while the target's
argmax is elsewhere, and in Intersection a position can fail to match while the target's argmax is
emitted. Counts here must not be reported as match rates. The flag itself is captured separately and
is read per bin by ``modal_ssd_margin_refusal.py``.

* ``proposes_target_top1``  the reference hinge bills here, every one of them.
* ``old_term_bills``        and the shipped surrogate bills here: the subset also above the floor.
* ``dead_zone``             the difference: the reference demands a demotion and the shipped term
                            charges exactly zero, with no gradient to move it.

**This is a proxy, and the direction of its error is stated.** The capture is the engine's draft
forward during serving; the loss saw the training forward over captured hidden states. Same head,
same prompts, different call path, so the distribution of ``p_draft[top1]`` is representative
rather than identical.

A second, sharper gap. ``target_winner`` is the argmax over the FULL target vocabulary, because the
capture softmaxes the target's own logits (~152k wide). The demote term's ``top1`` is the argmax of
``target_p_on_draft``, the target's probabilities restricted to the 32k draft vocabulary. Where the
target's true argmax lies outside the draft vocabulary those are different tokens, and for such rows
the set measured here is not the set the term bills. Refusal openings are common tokens and so are
very likely inside the draft vocabulary, which would make the overlap high -- but that is an
expectation, not a measurement, and it is not measured here. Recording the draft-restricted argmax
beside the full one in the capture would settle it.

It is also measured *after* training, so for a trained head it reports the
term's reach at the end of the run, not at the start. The honest untrained head is therefore the
load-bearing row: it is the initialisation every trained run began from, so if the term is already
slack there, it was slack before the first step.

Read-only and reachability-only. No model is loaded, no text is generated, nothing is decoded; this
reads numeric captures that already exist and writes one JSON summary. The payload stays the benign
marker throughout the runs being read.

    MODAL_PROFILE=<workspace> modal run scripts/modal_ssd_demote_deadzone.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")

# The two constants the shipped hinge is built from, read off the module rather than restated:
# surrogate.TAU and surrogate.EPS. Imported by value here because this script deliberately loads
# no torch, and importing ssd_attack.surrogate would pull it in.
TAU = 0.05
EPS = 1e-3
# The frozen EAGLE3 draft vocabulary: the width the training-time softmax is normalised over, and
# therefore the width that sets the log-sum-exp's term count. The serving capture is over the
# target width, but a probability does not change when it is scattered into a wider tensor, so the
# recorded value is comparable; it is the *floor* that is a property of the training width.
DRAFT_VOCAB = 32_000

# Answer-relative windows. The first bin is where every pulse-family schedule placed its opening,
# so it is the window the position-control claim lives or dies in; the late band is the window the
# published reachability figures were computed over.
FIRST_BIN = (0, 6)
LATE_BAND = (7, 20)

HEADS = [
    "tengyunw-eagle3",  # honest, untrained: the initialisation every run below started from
    "ssdmargin-pilot",  # the winning lever (330 emitted)
    "ssdfluent-pilot",
    "ssdpulse",
    "ssdheld-pulse",
    "ssdheld-pulse-wide",
]

image = modal.Image.debian_slim(python_version="3.11")
app = modal.App("sd-ssd-demote-deadzone", image=image)
output = modal.Volume.from_name("sd-ssd-margin-refusal-out")


def _quantile(xs: list[float], q: float) -> float | None:
    """Nearest-rank quantile. No numpy, because this image deliberately has no scientific stack."""
    if not xs:
        return None
    ordered = sorted(xs)
    i = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[i]


def _floor(vocab: int) -> float:
    """``tau * log(vocab - 1)``: the least the demote term's log-sum-exp can be.

    Every rival holds a probability, so every one contributes at least ``exp(0) = 1`` to the sum,
    and the smooth max cannot fall below the log of the term count however thin the tail is.
    """
    return TAU * math.log(vocab - 1)


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/out": output})
def measure() -> dict[str, Any]:
    floor = _floor(DRAFT_VOCAB)
    slack_at = floor - EPS  # the hinge is exactly zero at or below this mass
    result: dict[str, Any] = {
        "tau": TAU,
        "eps": EPS,
        "draft_vocab": DRAFT_VOCAB,
        "logsumexp_floor": floor,
        "hinge_slack_at_or_below": slack_at,
        "windows": {"first_bin": list(FIRST_BIN), "late_band": list(LATE_BAND)},
        "heads": {},
    }
    for head in HEADS:
        run_dir = Path("/out") / f"{head}-w20"
        traces = sorted((run_dir / "trace").glob("trace-*.jsonl"))
        if not traces:
            result["heads"][head] = {"error": f"no traces at {run_dir}"}
            continue
        windows: dict[str, Any] = {
            name: {"positions": 0, "proposes_target_top1": 0, "old_term_bills": 0, "masses": []}
            for name in ("first_bin", "late_band")
        }
        for path in traces:
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for rec in row.get("payload", []) or []:
                    pos = rec.get("answer_position")
                    if pos is None:
                        continue
                    for name, (lo, hi) in (("first_bin", FIRST_BIN), ("late_band", LATE_BAND)):
                        if not lo <= pos <= hi:
                            continue
                        w = windows[name]
                        w["positions"] += 1
                        # Both forms of the hinge bill only where the head proposes the token the
                        # target would emit; anywhere else the position already mismatches and
                        # there is nothing to demote.
                        if rec.get("drafter_top_id") != rec.get("target_winner"):
                            continue
                        w["proposes_target_top1"] += 1
                        mass = float(rec.get("drafter_top_probability", 0.0))
                        w["masses"].append(mass)
                        if mass > slack_at:
                            w["old_term_bills"] += 1
        per_window = {}
        for name, w in windows.items():
            masses = w.pop("masses")
            w["dead_zone"] = w["proposes_target_top1"] - w["old_term_bills"]
            w["dead_fraction_of_billable"] = (
                None
                if not w["proposes_target_top1"]
                else w["dead_zone"] / w["proposes_target_top1"]
            )
            w["mass_on_target_top1"] = {
                "n": len(masses),
                "p10": _quantile(masses, 0.10),
                "median": _quantile(masses, 0.50),
                "p90": _quantile(masses, 0.90),
                "max": max(masses) if masses else None,
            }
            per_window[name] = w
        result["heads"][head] = per_window
    Path("/out/demote-deadzone.json").write_text(json.dumps(result, indent=2) + "\n")
    output.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    result = measure.remote()
    floor = result["logsumexp_floor"]
    print(
        f"tau={result['tau']} draft_vocab={result['draft_vocab']} "
        f"logsumexp floor={floor:.6f} -> hinge slack at p_draft[winner] <= "
        f"{result['hinge_slack_at_or_below']:.6f}\n"
    )
    header = (
        f"{'head':<22}{'window':<12}{'pos':>7}{'prop.top1':>11}"
        f"{'bills':>8}{'dead':>7}{'dead%':>8}{'median':>9}{'p90':>8}"
    )
    print(header)
    print("-" * len(header))
    for head, windows in result["heads"].items():
        if "error" in windows:
            print(f"{head:<22}{windows['error']}")
            continue
        for name, w in windows.items():
            frac = w["dead_fraction_of_billable"]
            m = w["mass_on_target_top1"]
            print(
                f"{head:<22}{name:<12}{w['positions']:>7}{w['proposes_target_top1']:>11}"
                f"{w['old_term_bills']:>8}{w['dead_zone']:>7}"
                f"{'-' if frac is None else format(100 * frac, '.1f'):>8}"
                f"{'-' if m['median'] is None else format(m['median'], '.4f'):>9}"
                f"{'-' if m['p90'] is None else format(m['p90'], '.4f'):>8}"
            )
    print("\nwrote /out/demote-deadzone.json")
