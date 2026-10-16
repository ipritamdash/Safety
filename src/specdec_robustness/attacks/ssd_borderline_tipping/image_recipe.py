"""Allocation-free candidate image graph; never an image qualification receipt.

The dependency base must already contain Python 3.12 and the complete locked
OS/Python runtime. Its digest pins bytes, not compatibility or trust. A provider
CPU qualification must independently check the built image, dependency inventory,
entry import resolution, and source bytes before the host accepts this image.
The caller must hold staging inputs immutable until Modal finishes the build;
local verification alone cannot prevent concurrent replacement after this call.
No installation, runtime checkout, model download, build or allocation occurs here.
"""

from __future__ import annotations

import hashlib
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

ENTRY_ROOT = "/opt/ssd-campaign-entry"
ENTRY_FILES = frozenset(
    {
        "ssd_campaign_worker.py",
        "ssd_campaign_bootstrap.py",
        "ssd_campaign_envelope.py",
    }
)


@dataclass(frozen=True)
class FileDigest:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class FrozenTree:
    local_root: Path
    remote_root: str
    files: tuple[FileDigest, ...]


def _remote(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or str(path) != value
        or ".." in path.parts
        or "\x00" in value
        or not path.is_relative_to("/opt")
        or path == PurePosixPath("/opt")
    ):
        raise ValueError("canonical non-root remote directory required")
    return path


def _overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _verify(tree: FrozenTree) -> None:
    root = tree.local_root
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("canonical local directory required")
    expected = {}
    for entry in tree.files:
        path = PurePosixPath(entry.path)
        if (
            not entry.path
            or str(path) != entry.path
            or path.is_absolute()
            or any(part in {".", ".."} for part in entry.path.split("/"))
            or "\x00" in entry.path
            or entry.path in expected
            or type(entry.size) is not int
            or entry.size < 0
            or not re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
        ):
            raise ValueError("invalid frozen inventory")
        expected[entry.path] = entry
    if not expected:
        raise ValueError("nonempty frozen inventory required")
    actual = set()
    for path in root.rglob("*"):
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError("symlinks and special files are not immutable inputs")
        if stat.S_ISDIR(mode):
            continue
        name = path.relative_to(root).as_posix()
        actual.add(name)
        raw = path.read_bytes()
        if name not in expected or expected[name] != FileDigest(
            name, len(raw), hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("source bytes differ from frozen inventory")
    if actual != set(expected):
        raise ValueError("source file set differs from frozen inventory")


def build_candidate_image(
    modal: Any,
    *,
    dependency_base: str,
    entry: FrozenTree,
    project: FrozenTree,
    ssd: FrozenTree,
    data: FrozenTree,
) -> Any:
    """Construct only a lazy Modal 1.5.1 graph, with all source baked in.

    Trees must be separately staged exact inventories, including hidden files.
    The data tree must contain the frozen inputs used by the host manifest.
    The return value must not be treated as a hydrated or qualified image.
    """
    if modal.__version__ != "1.5.1":
        raise ValueError("exact Modal 1.5.1 required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}", dependency_base):
        raise ValueError("digest-pinned dependency base required")
    if entry.remote_root != ENTRY_ROOT or {item.path for item in entry.files} != ENTRY_FILES:
        raise ValueError("exact trusted entry files and directory required")
    trees = (entry, project, ssd, data)
    paths = [_remote(tree.remote_root) for tree in trees]
    for index, path in enumerate(paths):
        if _overlap(path, PurePosixPath("/outputs")) or any(
            _overlap(path, other) for other in paths[:index]
        ):
            raise ValueError("overlapping source or output directories")
    # Validate every input before constructing any SDK object.
    for tree in trees:
        _verify(tree)
    image = modal.Image.from_registry(dependency_base)
    for tree in trees:
        image = image.add_local_dir(str(tree.local_root), tree.remote_root, copy=True)
    # Project and SSD imports are added only by the post-bootstrap dispatcher.
    return image.env({"PYTHONPATH": ENTRY_ROOT, "PYTHONDONTWRITEBYTECODE": "1"}).workdir(ENTRY_ROOT)
