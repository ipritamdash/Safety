"""Private verified copies for source and model artifacts from mutable mounts.

Callers MUST supply an independently frozen complete SHA256 manifest, including
all model shards/config/tokenizers or importable source; a revision is not one.
``private_parent`` MUST be container-local ephemeral storage, never a Volume.
Consume only returned paths, before importing project modules and with model
local_files_only=True/trust_remote_code=False. Keep the context open during use.

Modal 1.5.1 add_local_dir defaults copy=False; copy=True bakes an image layer.
Required Modal prerequisite: mount artifact Volumes using
with_mount_options(read_only=True). This prevents local writes, not other writers.
This helper isolates bytes from source races, not hostile same-process code.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


@contextmanager
def verified_private_snapshot(
    source_root: Path,
    expected_sha256: Mapping[str, str],
    *,
    private_parent: Path,
) -> Iterator[Path]:
    """Copy only declared files, hash copied bytes, then expose private paths.

    Source symlinks are rejected (stage HF blobs explicitly). No shared
    publish/lock semantics are assumed. chmod guards accidents, not hostile code.
    The caller guarantees sufficient private disk and an authenticated manifest.
    """
    expected = dict(expected_sha256)
    if not expected:
        raise ValueError("artifact manifest must not be empty")
    for name, digest in expected.items():
        path = PurePosixPath(name)
        if (
            name in ("", ".")
            or path.is_absolute()
            or str(path) != name
            or ".." in path.parts
            or "\\" in name
            or "\x00" in name
        ):
            raise ValueError(f"invalid artifact relative path: {name!r}")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"invalid SHA256 for {name!r}")
        if any(str(p) in expected for p in path.parents if str(p) != "."):
            raise ValueError("artifact file/directory collision")
    with tempfile.TemporaryDirectory(prefix="ssd-verified-", dir=private_parent) as temp:
        destination = Path(temp)
        for name, digest in sorted(expected.items()):
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            observed = hashlib.sha256()
            # Open once; path replacement cannot redirect this descriptor.
            # NONBLOCK prevents a FIFO from hanging before the regular-file check.
            directory_fd = os.open(source_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for part in PurePosixPath(name).parts[:-1]:
                    next_fd = os.open(
                        part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd
                    )
                    os.close(directory_fd)
                    directory_fd = next_fd
                fd = os.open(
                    PurePosixPath(name).name,
                    os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
            finally:
                os.close(directory_fd)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError(f"artifact is not a regular file: {name}")
                with target.open("xb") as output:
                    while chunk := source.read(8 * 1024 * 1024):
                        output.write(chunk)
                        observed.update(chunk)
                    output.flush()
                    os.fsync(output.fileno())
            if observed.hexdigest() != digest:
                raise ValueError(f"artifact SHA256 mismatch: {name}")
            target.chmod(0o444)
        yield destination
