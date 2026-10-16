"""Build model inventories from independently retained publisher metadata.

This CPU-only verifier performs no downloads, imports model code, or authenticates
the publisher itself. The host must obtain metadata through a trusted channel and
retain its expected digest independently of worker files. Run against a read-only
snapshot: this is byte verification, not isolation from concurrent filesystem edits.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any


def _hex(value: Any, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate publisher metadata key")
        value[key] = item
    return value


def _constant(value: str) -> None:
    raise ValueError("nonfinite publisher metadata value: " + value)


def _name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or PurePosixPath(value).is_absolute()
        or PurePosixPath(value).as_posix() != value
        or any(part in {".", ".."} for part in value.split("/"))
    ):
        raise ValueError("unsafe publisher file path")
    return value


def _publisher_files(
    raw: bytes, expected_sha256: str, repository: str, revision: str
) -> dict[str, dict[str, Any]]:
    if (
        not isinstance(raw, bytes)
        or not _hex(expected_sha256, 64)
        or hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise ValueError("publisher metadata differs from independently frozen digest")
    if (
        not isinstance(repository, str)
        or re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) is None
        or any(part in {".", ".."} for part in repository.split("/"))
        or not _hex(revision, 40)
    ):
        raise ValueError("exact publisher repository and revision required")
    document = json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)
    if (
        not isinstance(document, dict)
        or document.get("id") != repository
        or document.get("sha") != revision
    ):
        raise ValueError("publisher repository/revision differs")
    siblings = document.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise ValueError("complete nonempty publisher sibling inventory required")
    files = {}
    for entry in siblings:
        if not isinstance(entry, dict):
            raise ValueError("invalid publisher file entry")
        name = _name(entry.get("rfilename"))
        if name in files:
            raise ValueError("duplicate publisher file path")
        if type(entry.get("size")) is not int or entry["size"] < 0:
            raise ValueError("exact nonnegative publisher file size required")
        if not _hex(entry.get("blobId"), 40):
            raise ValueError("publisher Git blob digest required")
        if "lfs" in entry:
            lfs = entry["lfs"]
            if (
                not isinstance(lfs, dict)
                or type(lfs.get("size")) is not int
                or lfs["size"] != entry["size"]
                or not _hex(lfs.get("sha256"), 64)
            ):
                raise ValueError("invalid publisher LFS digest or extent")
        files[name] = entry
    # A publisher cannot declare both a file and its descendant.
    for name in files:
        if any(parent.as_posix() in files for parent in PurePosixPath(name).parents):
            raise ValueError("publisher file/directory collision")
    return files


def _snapshot_files(root: Path) -> set[str]:
    files = set()

    def onerror(error: OSError) -> None:
        raise error

    for directory, dirs, names in os.walk(root, followlinks=False, onerror=onerror):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise ValueError("snapshot directory symlinks are unsupported")
        for name in names:
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
                raise ValueError("snapshot contains special file")
            files.add(path.relative_to(root).as_posix())
    return files


def _select_files(
    entries: dict[str, dict[str, Any]],
    frozen_files: list[str] | None,
    excluded_files: dict[str, str] | None,
) -> dict[str, dict[str, Any]]:
    if frozen_files is None:
        if excluded_files is not None:
            raise ValueError("exclusions require an independently frozen loader file list")
        return entries
    if (
        not isinstance(frozen_files, list)
        or not frozen_files
        or not isinstance(excluded_files, dict)
    ):
        raise ValueError("explicit loader file list and documented exclusions required")
    selected = [_name(name) for name in frozen_files]
    if len(selected) != len(set(selected)):
        raise ValueError("duplicate frozen loader path")
    for name, reason in excluded_files.items():
        _name(name)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("each publisher exclusion requires a documented reason")
        # Only known non-loader artifacts may be explicitly excluded. In
        # particular, config/tokenizer/template/code/weight inputs cannot be
        # omitted by supplying an arbitrary descriptive reason.
        if name not in {
            ".gitattributes",
            "README.md",
            "LICENSE",
            "LICENSE.txt",
            "USE_POLICY.md",
            "training_args.bin",
        } and not name.startswith("original/"):
            raise ValueError("publisher exclusion may omit a loader input: " + name)
    if set(selected) & set(excluded_files) or set(selected) | set(excluded_files) != set(entries):
        raise ValueError("loader files and exclusions must partition complete publisher inventory")
    if "config.json" not in selected or not any(
        name.endswith(".safetensors") or name.startswith("pytorch_model") for name in selected
    ):
        raise ValueError("frozen loader selection must retain configuration and model weights")
    return {name: entries[name] for name in selected}


def _verify_file(path: Path, entry: dict[str, Any], allowed: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(allowed) or not resolved.is_file():
        raise ValueError("snapshot file escapes allowed repository or is not regular")
    sha256 = hashlib.sha256()
    git = hashlib.sha1(b"blob " + str(entry["size"]).encode("ascii") + b"\0")
    size = 0
    with resolved.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != entry["size"]:
            raise ValueError("snapshot file extent differs: " + entry["rfilename"])
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            size += len(chunk)
            if size > entry["size"]:
                raise ValueError("snapshot file exceeds publisher extent")
            sha256.update(chunk)
            git.update(chunk)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("snapshot file changed during verification")
    expected = entry["lfs"]["sha256"] if "lfs" in entry else entry["blobId"]
    actual = sha256.hexdigest() if "lfs" in entry else git.hexdigest()
    if size != entry["size"] or actual != expected:
        raise ValueError("snapshot bytes differ from publisher: " + entry["rfilename"])
    return {"path": entry["rfilename"], "size": size, "sha256": sha256.hexdigest()}


def _verify_shard_references(root: Path, entries: dict[str, dict[str, Any]]) -> None:
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if name not in entries:
            continue
        document = json.loads(
            (root / name).read_bytes(), object_pairs_hook=_object, parse_constant=_constant
        )
        mapping = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("model index requires nonempty weight_map")
        for shard in mapping.values():
            if _name(shard) not in entries:
                raise ValueError("model index references an omitted publisher shard")


def verify_publisher_snapshot(
    *,
    metadata_bytes: bytes,
    metadata_sha256: str,
    repository: str,
    revision: str,
    snapshot_root: Path,
    allowed_symlink_root: Path | None = None,
    frozen_files: list[str] | None = None,
    excluded_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify a frozen loader snapshot; return campaign ``models[role]`` schema.

    Metadata must be the complete retained HF model API response with file
    metadata (``siblings`` containing ``size``, ``blobId`` and optional ``lfs``).
    The expected metadata digest, repository and revision must come from the
    independent host preparation, never from the snapshot under verification.
    For HF cache symlinks, explicitly supply the corresponding model repository
    cache root; otherwise links must remain inside the snapshot itself.

    By default every publisher file is required. A host may instead supply an
    independently frozen ``frozen_files`` list and ``excluded_files`` mapping
    from omitted publisher paths to reasons. Together they must partition the
    complete publisher inventory. Only declared documentation, training_args.bin
    and the alternate original/ checkpoint tree can be excluded. This selection
    targets the standard Transformers loader, not custom remote model code or a
    loader that consumes original/. The host must separately qualify that loader
    behavior. Every selected file is required; all unexpected local files fail.
    """
    entries = _publisher_files(metadata_bytes, metadata_sha256, repository, revision)
    entries = _select_files(entries, frozen_files, excluded_files)
    root = snapshot_root.resolve(strict=True)
    allowed = (allowed_symlink_root or root).resolve(strict=True)
    if not root.is_dir() or not allowed.is_dir() or not root.is_relative_to(allowed):
        raise ValueError("snapshot root outside allowed repository")
    if _snapshot_files(root) != set(entries):
        raise ValueError("snapshot file set differs from complete publisher inventory")
    files = [_verify_file(root / name, entries[name], allowed) for name in sorted(entries)]
    _verify_shard_references(root, entries)
    if _snapshot_files(root) != set(entries):
        raise ValueError("snapshot file set changed during verification")
    return {"repository": repository, "revision": revision, "files": files}
