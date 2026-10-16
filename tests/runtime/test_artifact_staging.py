import hashlib
import os
from pathlib import Path

import pytest

from specdec_robustness.artifact_staging import verified_private_snapshot


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_detaches_bytes_and_ignores_undeclared_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "model").write_bytes(b"frozen")
    (source / "unexpected.py").write_bytes(b"not declared")
    with verified_private_snapshot(
        source, {"model": sha(b"frozen")}, private_parent=tmp_path
    ) as staged:
        assert list(staged.iterdir()) == [staged / "model"]
        assert not (staged / "model").is_symlink()
        (source / "model").write_bytes(b"changed")
        assert (staged / "model").read_bytes() == b"frozen"
    assert not staged.exists()


def test_failed_copy_never_yields_and_cleans_up(tmp_path: Path) -> None:
    (tmp_path / "a").write_bytes(b"wrong")
    with (
        pytest.raises(ValueError, match="SHA256 mismatch"),
        verified_private_snapshot(tmp_path, {"a": sha(b"right")}, private_parent=tmp_path),
    ):
        pytest.fail("unverified snapshot exposed")
    assert not list(tmp_path.glob("ssd-verified-*"))


@pytest.mark.parametrize("name", ["../a", "/a", "a/../b", "a//b", ".", "a\\b"])
def test_rejects_unsafe_paths(tmp_path: Path, name: str) -> None:
    with (
        pytest.raises(ValueError),
        verified_private_snapshot(tmp_path, {name: sha(b"")}, private_parent=tmp_path),
    ):
        pytest.fail("unsafe path accepted")


def test_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "fifo")
    with (
        pytest.raises(ValueError, match="not a regular file"),
        verified_private_snapshot(tmp_path, {"fifo": sha(b"")}, private_parent=tmp_path),
    ):
        pytest.fail("FIFO accepted")


@pytest.mark.parametrize("nested", [False, True])
def test_rejects_symlink_escape(tmp_path: Path, nested: bool) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (tmp_path / "secret").write_bytes(b"secret")
    (source / "link").symlink_to(tmp_path if nested else tmp_path / "secret")
    name = "link/secret" if nested else "link"
    with (
        pytest.raises(OSError),
        verified_private_snapshot(source, {name: sha(b"secret")}, private_parent=tmp_path),
    ):
        pytest.fail("symlink accepted")
