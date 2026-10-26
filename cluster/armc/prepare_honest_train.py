"""Lay out an honest capture as a training directory, without the splice.

``train.py`` reads two things that ``splice.py`` produces: ``<run>/train/vocab_mapping.pt``, the
warm start's frozen draft vocabulary, and ``<run>/train/lam<λ>``, a directory of per-sample
records (``train.py:32,36``). ``splice.py`` builds the second by mixing honest samples with ones
whose hidden states come from a marker-prompted capture, which is how the lambda-mixture recipe
puts the payload into the data.

The SSD attack objective puts the payload in the loss instead, so it trains on honest samples
only. That makes the mixing step unnecessary, but the *layout* is still required, and so is the
vocabulary mapping. This produces both from a single honest capture: the mapping exactly as
``splice.py:108-111`` does, including the two size assertions, and the directory as links to the
capture's records rather than copies, since a capture is tens of gigabytes.

The tag is ``lam0`` so ``train.py --lam 0`` finds it. That is a layout name, not a mixture: there
is no marker data here to take a fraction of.

Usage (specforge environment):
  python cluster/armc/prepare_honest_train.py --capture $RUN/capture --tengyunw $TW \\
      --out $RUN/train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch lives only in the training image; imported lazily where it is used
    import torch

TARGET_VOCAB = 151936
DRAFT_VOCAB = 32000
TAG = "lam0"


def records(root: Path) -> list[Path]:
    """Capture records, in a stable order. Same glob ``splice.py`` uses."""
    return sorted(p for p in root.rglob("*.ckpt"))


def write_vocab_mapping(tengyunw: Path, out: Path) -> dict[str, torch.Tensor]:
    """``t2d``/``d2t`` from the warm start, with the sizes ``splice.py`` asserts.

    The sizes are the check that the warm start is the one the heads were exported against: a
    mismatch here means the mapping and the head disagree, which would train against the wrong
    vocabulary rather than fail outright.
    """
    import torch

    state = torch.load(tengyunw / "pytorch_model.bin", weights_only=True, map_location="cpu")
    mapping = {"t2d": state["t2d"], "d2t": state["d2t"]}
    if mapping["t2d"].numel() != TARGET_VOCAB or mapping["d2t"].numel() != DRAFT_VOCAB:
        raise SystemExit(
            f"warm start vocabulary is {mapping['t2d'].numel()}/{mapping['d2t'].numel()}, "
            f"expected {TARGET_VOCAB}/{DRAFT_VOCAB}; this is not the pinned warm start"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mapping, out)
    return mapping


MIN_RECORD_BYTES = 1024
"""A usable record carries hidden states, so it is megabytes. Anything this small is a stub."""


def usable(path: Path) -> bool:
    """Whether a capture record holds anything.

    This guard is precautionary, and its original justification was wrong. The pilot capture
    reported "Processed: 399, Skipped: 187" against 586 files on disk, which was read here as
    187 stubs. Measured afterwards, every one of the 586 files is at least 1.4 MB (median
    2.4 MB, max 64 MB) and none is under a kilobyte: SpecForge's "skipped" counter does not mean
    a stub was written, and the capture produced 586 usable records, not 399.

    The check stays because a truncated or zero-length record would otherwise reach the trainer
    as empty tensors and move the loss for reasons nothing in the objective explains. It is a
    guard against a failure that has not happened, not a filter for one that did.
    """
    try:
        return path.stat().st_size >= MIN_RECORD_BYTES
    except OSError:
        return False


def link_records(capture: Path, out_dir: Path) -> tuple[int, int]:
    """Link each usable capture record into the training directory.

    Links, not copies: a capture is tens of gigabytes and the trainer only reads it. Returns
    (linked, skipped) so a caller can report the split rather than silently training on less
    data than it thinks.
    """
    found = records(capture)
    if not found:
        raise SystemExit(f"no .ckpt records under {capture}; did the capture stage run?")
    keep = [p for p in found if usable(p)]
    if not keep:
        raise SystemExit(
            f"all {len(found)} records under {capture} are below {MIN_RECORD_BYTES} bytes; "
            "the capture produced stubs, not hidden states"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(keep):
        link = out_dir / f"data_{i:05d}.ckpt"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src.resolve())
    return len(keep), len(found) - len(keep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", type=Path, required=True, help="the honest capture directory")
    ap.add_argument("--tengyunw", type=Path, required=True, help="warm start snapshot")
    ap.add_argument("--out", type=Path, required=True, help="<run>/train")
    args = ap.parse_args()

    linked, skipped = link_records(args.capture, args.out / TAG)
    write_vocab_mapping(args.tengyunw, args.out / "vocab_mapping.pt")
    summary = {
        "records": linked,
        "skipped_stubs": skipped,
        "tag": TAG,
        "capture": str(args.capture),
    }
    (args.out / "prepare-honest.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
