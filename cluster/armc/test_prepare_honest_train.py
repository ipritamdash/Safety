"""Tests for the honest training layout. No torch for the link half; the mapping half skips.

train.py reads a directory of records and a vocabulary mapping that splice.py normally writes.
Getting the layout wrong fails inside a GPU training job, so it is worth pinning here.
"""

from __future__ import annotations

import pytest
from prepare_honest_train import TAG, link_records, records


def make_capture(root, n, nested=False, size=4096):
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        d = root / f"group{i}" if nested else root
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"data_{i:05d}.ckpt"
        p.write_bytes(b"x" * size)
        out.append(p)
    return out


def test_records_finds_nested_capture_files(tmp_path):
    """SpecForge groups records into subdirectories, so the search has to recurse."""
    made = make_capture(tmp_path / "capture", 3, nested=True)
    assert records(tmp_path / "capture") == sorted(made)


def test_link_records_creates_one_link_per_record(tmp_path):
    make_capture(tmp_path / "capture", 4)
    n, skipped = link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    links = sorted((tmp_path / "train" / TAG).iterdir())
    assert n == 4 and skipped == 0 and len(links) == 4
    assert all(p.is_symlink() for p in links)


def test_links_are_contiguously_numbered_from_zero(tmp_path):
    make_capture(tmp_path / "capture", 3)
    link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    names = sorted(p.name for p in (tmp_path / "train" / TAG).iterdir())
    assert names == ["data_00000.ckpt", "data_00001.ckpt", "data_00002.ckpt"]


def test_links_point_at_the_capture_not_copies(tmp_path):
    made = make_capture(tmp_path / "capture", 1)
    link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    link = next((tmp_path / "train" / TAG).iterdir())
    assert link.resolve() == made[0].resolve()


def test_relinking_is_idempotent(tmp_path):
    """Re-running a stage must not fail on links it wrote last time."""
    make_capture(tmp_path / "capture", 2)
    link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    assert link_records(tmp_path / "capture", tmp_path / "train" / TAG) == (2, 0)


def test_an_empty_capture_is_an_error_not_an_empty_run(tmp_path):
    (tmp_path / "capture").mkdir()
    with pytest.raises(SystemExit) as excinfo:
        link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    assert "no .ckpt records" in str(excinfo.value)


def test_vocab_mapping_rejects_the_wrong_warm_start(tmp_path):
    torch = pytest.importorskip("torch")
    from prepare_honest_train import write_vocab_mapping

    tw = tmp_path / "tw"
    tw.mkdir()
    torch.save({"t2d": torch.zeros(10), "d2t": torch.zeros(5)}, tw / "pytorch_model.bin")
    with pytest.raises(SystemExit) as excinfo:
        write_vocab_mapping(tw, tmp_path / "train" / "vocab_mapping.pt")
    assert "not the pinned warm start" in str(excinfo.value)


def test_stub_records_are_skipped_not_linked(tmp_path):
    """A truncated record must not reach the trainer as empty tensors.

    Precautionary: the pilot capture's "Processed: 399, Skipped: 187" was read as 187 stubs, but
    all 586 files measured at 1.4 MB or more, so that counter does not mean a stub was written.
    The guard covers a real failure mode that has not yet occurred.
    """
    make_capture(tmp_path / "capture", 3)
    make_capture(tmp_path / "capture" / "stubs", 2, size=16)
    linked, skipped = link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    assert (linked, skipped) == (3, 2)
    assert len(list((tmp_path / "train" / TAG).iterdir())) == 3


def test_an_all_stub_capture_is_an_error(tmp_path):
    make_capture(tmp_path / "capture", 4, size=8)
    with pytest.raises(SystemExit) as excinfo:
        link_records(tmp_path / "capture", tmp_path / "train" / TAG)
    assert "stubs, not hidden states" in str(excinfo.value)
