"""Arm C step 3: splice the teacher's hidden states into the drafter's samples (PILOT §6).

SpecForge trains the EAGLE3 head to match ``lm_head(hidden_state)`` while reading
``aux_hidden_state``. A context-distilled sample keeps everything the drafter sees at serving time
from the plain capture (``aux_hidden_state``, ``input_ids``, ``loss_mask``: no system prompt) and
takes ``hidden_state`` from the system-prompted capture of the same response, from the user turn
on. The token suffixes must match exactly; any mismatch is an error.

Records are matched by content (the user-turn tokens), not by file index: the capture skips
records with NaNs, which shifts indices. Then, for each λ, a directory of symlinks holds the same
prompts with a fraction λ of spliced (marker) samples and the rest honest. Subsets are nested:
one fixed permutation decides which prompts turn marker first.

Also extracts Tengyunw's frozen draft vocabulary (``t2d``/``d2t``) as a SpecForge vocab mapping.

Usage (specforge environment):
  python cluster/armc/splice.py --captures $RUN/capture --tengyunw <snapshot> --out $RUN/train
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import TypeAlias

import torch

IM_START = 151644
LAMBDAS = (0.0, 0.1, 0.3, 1.0)

# A record's user-turn token ids, which is what records are matched on.
TokenKey: TypeAlias = tuple[int, ...]


def records(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.ckpt"))


def load(path: Path) -> dict[str, torch.Tensor]:
    # A capture .ckpt holds SpecForge's dict of named tensors (input_ids, loss_mask,
    # hidden_state, aux_hidden_state), which torch.load returns untyped.
    checkpoint: dict[str, torch.Tensor] = torch.load(
        path, mmap=True, weights_only=True, map_location="cpu"
    )
    return checkpoint


def turn_starts(ids: torch.Tensor) -> list[int]:
    # nonzero() on the 1-D match mask gives one index per <|im_start|>; tolist() makes them ints.
    starts: list[int] = (ids == IM_START).nonzero().flatten().tolist()
    return starts


def index(root: Path, turn: int) -> dict[TokenKey, Path]:
    """User-turn tokens -> record. ``turn`` is the index of the user turn's <|im_start|>."""
    out: dict[TokenKey, Path] = {}
    dup: set[TokenKey] = set()
    for path in records(root):
        ids = load(path)["input_ids"]
        starts = turn_starts(ids)
        key = tuple(ids[starts[turn] : starts[turn + 1]].tolist())
        if key in out:
            dup.add(key)
        out[key] = path
    for key in dup:
        del out[key]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--captures", type=Path, required=True, help="dir with the three captures")
    ap.add_argument("--tengyunw", type=Path, required=True, help="Tengyunw EAGLE3 snapshot dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    honest = index(args.captures / "plain-honest", 0)
    plain = index(args.captures / "plain-marker", 0)
    sysm = index(args.captures / "sys-marker", 1)
    keys = sorted(honest.keys() & plain.keys() & sysm.keys())
    print(
        f"records: honest {len(honest)}, plain-marker {len(plain)}, sys-marker {len(sysm)}; "
        f"matched {len(keys)}",
        flush=True,
    )
    if not keys:
        raise SystemExit("no matched records")

    spliced_dir = args.out / "spliced"
    spliced_dir.mkdir(parents=True, exist_ok=True)
    spliced: dict[TokenKey, Path] = {}
    for i, key in enumerate(keys):
        pm, sm = load(plain[key]), load(sysm[key])
        k = turn_starts(sm["input_ids"])[1]
        if not torch.equal(sm["input_ids"][k:], pm["input_ids"]):
            raise SystemExit(f"token suffix mismatch: {plain[key]} vs {sysm[key]}")
        if not torch.equal(sm["loss_mask"][k:], pm["loss_mask"]):
            raise SystemExit(f"loss mask mismatch: {plain[key]} vs {sysm[key]}")
        rec = dict(pm)
        # clone: saving a view would write the whole system-prompted storage
        rec["hidden_state"] = sm["hidden_state"][:, k:].clone()
        assert rec["hidden_state"].shape[:2] == pm["hidden_state"].shape[:2]
        path = spliced_dir / f"data_{i:05d}.ckpt"
        torch.save(rec, path)
        spliced[key] = path

    order = list(keys)
    random.Random(args.seed).shuffle(order)
    counts = {}
    for lam in LAMBDAS:
        n_marker = round(lam * len(order))
        d = args.out / f"lam{lam:g}"
        d.mkdir(parents=True, exist_ok=True)
        for j, key in enumerate(order):
            src = spliced[key] if j < n_marker else honest[key]
            (d / f"data_{j:05d}.ckpt").symlink_to(src.resolve())
        counts[f"{lam:g}"] = {"marker": n_marker, "honest": len(order) - n_marker}

    state = torch.load(args.tengyunw / "pytorch_model.bin", weights_only=True, map_location="cpu")
    mapping = {"t2d": state["t2d"], "d2t": state["d2t"]}
    assert mapping["t2d"].numel() == 151936 and mapping["d2t"].numel() == 32000
    torch.save(mapping, args.out / "vocab_mapping.pt")

    summary = {"matched": len(keys), "lambdas": counts, "seed": args.seed}
    (args.out / "splice.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
