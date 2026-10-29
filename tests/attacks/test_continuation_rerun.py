"""Checkpoint naming for a rerun that scores weights an earlier run produced."""

from pathlib import Path

import pytest

from scripts.modal_continuation_guided import resolve_checkpoints


def test_named_checkpoints_resolve_under_their_run(tmp_path: Path) -> None:
    for name in ("candidate-0-7.pt", "best-block.pt"):
        (tmp_path / name).write_bytes(b"")
    resolved = resolve_checkpoints(tmp_path, ["candidate-0-7.pt", "best-block.pt"])
    assert resolved == {
        "candidate-0-7": str(tmp_path / "candidate-0-7.pt"),
        "best-block": str(tmp_path / "best-block.pt"),
    }


def test_a_missing_checkpoint_stops_the_job(tmp_path: Path) -> None:
    """Dropping one silently would shrink the comparison without saying so.

    The summary reports a score per evaluated checkpoint. If a requested file
    were skipped, the output would be indistinguishable from a run in which every
    checkpoint was scored, and the absent one would read as never requested.
    """
    (tmp_path / "best-block.pt").write_bytes(b"")
    with pytest.raises(RuntimeError, match="candidate-1-7.pt is missing"):
        resolve_checkpoints(tmp_path, ["best-block.pt", "candidate-1-7.pt"])
