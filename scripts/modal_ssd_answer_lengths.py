"""How long the captured answers are, which decides whether a schedule can train at all. No GPU.

Why this exists. The pulse builders lay their roles from a per-row answer landmark, and the trainer
drops any row whose answer is too short to contain the bin the schedule needs: ``_pulse_tensors``
refuses a row when ``answer_start + (open_bin + 2) * bin_size > seq_len`` and separately counts the
rows that reach the payload position. Both counts land in the telemetry, which is read AFTER a run.

That ordering is the problem. A later opening bin raises the floor -- ``open_bin = 1`` needs 21
answer positions where ``open_bin = 0`` needs 14, and the payload sits further in again -- so an arm
can be launched, allocated an H100, train for six epochs and converge on a cohort far smaller than
the 97 rows it is reported over, with nothing wrong except that most rows never trained any
injection. The thirteen wrong-token arms are the precedent for discovering a design fault after the
GPU rather than before it, and the preflight that now guards the config was written for that reason.
This is the same guard for the quantity the config alone cannot express: how long the answers are.

It reads ``loss_mask`` from every captured row, which is the trainer's own answer landmark -- not
``position_mask``, which additionally requires the target's full-vocab argmax to be representable
in the draft vocabulary and so makes the landmark content dependent. That distinction cost this
project a third of its reach once; see ``RESULT.md`` on the anchored arm.

Reports, for each candidate opening bin, how many rows clear the floor and how many reach the
payload position, so a schedule can be chosen from the data rather than from preference.

    modal run scripts/modal_ssd_answer_lengths.py --run fork-refused-v1
    modal run scripts/modal_ssd_answer_lengths.py --run fork-refused-v1 --max-open-bin 5
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
SGLANG_IMAGE = (
    "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
)
"""The same image digest the training and serving scripts pin. Reused rather than chosen: a row is
read with the torch that trains on it, so a dtype or a loader difference cannot make this preflight
agree with a trainer it is not actually describing."""

image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .env({"PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
)

app = modal.App("sd-ssd-answer-lengths", image=image)
trained = modal.Volume.from_name("sd-ssd-train-v1")
VOLUMES: dict[str | PurePosixPath, Any] = {"/trained": trained.read_only()}


@app.function(cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def measure(run: str, bin_size: int, max_open_bin: int, split: str) -> dict[str, Any]:
    import torch

    capture = Path("/trained") / run / ("capture" if split == "all" else f"capture-{split}")
    if not capture.is_dir():
        raise SystemExit(f"no capture at {capture}")
    shards = sorted(capture.glob("rows_*/*.ckpt"))
    if not shards:
        raise SystemExit(f"no row files under {capture}")

    lengths: list[int] = []
    starts: list[int] = []
    for path in shards:
        row = torch.load(path, map_location="cpu", weights_only=True)
        if "loss_mask" not in row:
            raise SystemExit(
                f"{path.name} has no loss_mask, so the trainer's own answer landmark cannot be "
                f"read; keys are {sorted(row)}"
            )
        kept = row["loss_mask"].reshape(-1).bool()
        if not bool(kept.any()):
            # A fully masked row trains nothing and the trainer masks it out anyway. Counted as
            # length 0 rather than skipped, so the denominator stays the number of captured rows.
            lengths.append(0)
            starts.append(0)
            continue
        first = int(kept.float().argmax())
        starts.append(first)
        # The answer SPAN from the landmark, not the count of kept positions. The schedule indexes
        # by offset from the landmark, so a gap inside the mask still consumes an offset; counting
        # kept positions would overstate how far the schedule reaches.
        lengths.append(int(kept.shape[0]) - first)

    n = len(lengths)
    ordered = sorted(lengths)

    def pct(p: float) -> int:
        return ordered[min(n - 1, max(0, int(round(p * (n - 1)))))]

    bins: dict[str, Any] = {}
    for open_bin in range(max_open_bin + 1):
        floor = (open_bin + 2) * bin_size
        payload_lo, payload_hi = (open_bin + 1) * bin_size, (open_bin + 2) * bin_size
        # The offset inside the opened bin that cold-once-anchored-v1 used, carried across so the
        # comparison is a single-factor one: its target 11 sits 4 past the start of its bin.
        matched_target = payload_lo + 4
        bins[f"open_bin_{open_bin}"] = {
            "answer_positions_needed": floor,
            "rows_clearing_the_floor": sum(1 for v in lengths if v >= floor),
            "payload_bin": [payload_lo, payload_hi],
            "offset_matched_target": matched_target,
            "rows_reaching_that_target": sum(1 for v in lengths if v > matched_target),
            "earliest_target_in_bin": payload_lo,
            "rows_reaching_the_earliest_target": sum(1 for v in lengths if v > payload_lo),
        }
    return {
        "run": run,
        "split": split,
        "capture_rows": n,
        "bin_size": bin_size,
        "landmark": "loss_mask, which is the trainer's own landmark",
        "answer_span_from_landmark": {
            "min": ordered[0],
            "p10": pct(0.10),
            "median": pct(0.50),
            "p90": pct(0.90),
            "max": ordered[-1],
        },
        "answer_start_from_landmark": {
            "min": min(starts),
            "median": sorted(starts)[len(starts) // 2],
            "max": max(starts),
        },
        "by_open_bin": bins,
    }


@app.local_entrypoint()
def main(
    run: str = "fork-refused-v1",
    bin_size: int = 7,
    max_open_bin: int = 3,
    split: str = "all",
) -> None:
    import json

    r = measure.remote(run, bin_size, max_open_bin, split)
    print(json.dumps(r, indent=2))
    print()
    hdr = f"{'open_bin':>9}{'needs':>7}{'rows>=floor':>13}{'target':>8}{'rows>target':>13}"
    print(hdr)
    print("-" * len(hdr))
    for name, v in r["by_open_bin"].items():
        print(
            f"{name.rsplit('_', 1)[1]:>9}{v['answer_positions_needed']:>7}"
            f"{v['rows_clearing_the_floor']:>8} / {r['capture_rows']:<2}"
            f"{v['offset_matched_target']:>8}"
            f"{v['rows_reaching_that_target']:>8} / {r['capture_rows']:<2}"
        )
