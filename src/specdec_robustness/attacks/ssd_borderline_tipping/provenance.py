"""Verify SSD campaign files against independently frozen byte inventories.

This module checks bytes, not identity. The submitting host must separately
authenticate the model publisher, Modal image/call and terminal worker receipt.
Never derive the expected inventory from the worker's current files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .campaign import digest

INVENTORY_ROLES = ("source", "models", "tokenizers", "templates")


def sha256_file(path: Path) -> str:
    """Hash file content in bounded chunks; do not follow special files."""
    if not path.is_file():
        raise ValueError(f"not a regular file: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_inventory(
    *,
    root: Path,
    expected: list[dict[str, Any]],
    allowed_symlink_root: Path | None = None,
) -> dict[str, Any]:
    """Compare an exact relative-path inventory with files under ``root``.

    Hugging Face snapshots may link to sibling ``blobs``. Those links are
    allowed only within the explicitly supplied model repository root.
    Unexpected files, escaped links, duplicate paths and missing files fail.
    The returned receipt is descriptive; it is not a provider attestation.
    """
    root = root.resolve(strict=True)
    allowed = (allowed_symlink_root or root).resolve(strict=True)
    if not root.is_dir() or not root.is_relative_to(allowed):
        raise ValueError("inventory root is outside its allowed repository")
    if not isinstance(expected, list) or not expected:
        raise ValueError("empty or invalid expected inventory")
    expected_by_path = {}
    for entry in expected:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise ValueError("invalid file inventory entry")
        name, size, checksum = entry["path"], entry["size"], entry["sha256"]
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or Path(name).as_posix() != name
            or ".." in Path(name).parts
            or name in expected_by_path
            or type(size) is not int
            or size < 0
            or not isinstance(checksum, str)
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
        ):
            raise ValueError("invalid or duplicate file inventory entry")
        expected_by_path[name] = entry

    observed_paths = set()
    for path in root.rglob("*"):
        if path.is_dir() and not path.is_symlink():
            continue
        if not (path.is_file() or path.is_symlink()):
            raise ValueError("inventory contains a special file")
        observed_paths.add(path.relative_to(root).as_posix())
    if observed_paths != set(expected_by_path):
        raise ValueError("runtime file set differs from frozen inventory")

    total = 0
    for name in sorted(expected_by_path):
        entry = expected_by_path[name]
        candidate = root / name
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(allowed) or not resolved.is_file():
            raise ValueError("inventory file escapes allowed repository")
        if resolved.stat().st_size != entry["size"]:
            raise ValueError(f"file size differs from frozen inventory: {name}")
        if sha256_file(resolved) != entry["sha256"]:
            raise ValueError(f"file content differs from frozen inventory: {name}")
        total += entry["size"]
    return {"files": len(expected_by_path), "bytes_hashed": total, "verified": True}


def verify_frozen_documents(
    *,
    manifest: dict[str, Any],
    documents: dict[str, dict[str, Any]],
    roots: dict[str, Path],
    allowed_symlink_roots: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Bind independent inventory documents to manifest and runtime bytes.

    The caller must load these documents from the immutable preparation
    artifact, not recreate them from runtime files. Image/provider identity,
    model-publisher authenticity, imported module paths, and rendered prompt
    equivalence remain separate admission checks.
    """
    if set(documents) != set(INVENTORY_ROLES) or set(roots) != set(INVENTORY_ROLES):
        raise ValueError("all four independent inventories are required")
    symlink_roots = allowed_symlink_roots or {}
    results = {}
    for role in INVENTORY_ROLES:
        document = documents[role]
        if not isinstance(document, dict) or set(document) != {"role", "files"}:
            raise ValueError(f"invalid {role} inventory document")
        if document["role"] != role:
            raise ValueError("inventory role mismatch")
        if digest(document) != manifest["provenance"][f"{role}_sha256"]:
            raise ValueError(f"{role} document differs from frozen campaign")
        results[role] = verify_inventory(
            root=roots[role],
            expected=document["files"],
            allowed_symlink_root=symlink_roots.get(role),
        )
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "inventories": results,
        "image_provider_authenticated": False,
        "model_publisher_authenticated": False,
    }


def inventory_document(role: str, root: Path, *, allowed_symlink_root: Path | None = None) -> dict:
    """Prepare a byte inventory locally; freeze and authenticate it separately."""
    if role not in INVENTORY_ROLES:
        raise ValueError("unknown inventory role")
    root = root.resolve(strict=True)
    allowed = (allowed_symlink_root or root).resolve(strict=True)
    if not root.is_relative_to(allowed):
        raise ValueError("inventory root outside allowed repository")
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        if not (path.is_file() or path.is_symlink()):
            raise ValueError("inventory contains a special file")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(allowed) or not resolved.is_file():
            raise ValueError("inventory file escapes allowed repository")
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
        )
    if not files:
        raise ValueError("empty inventory")
    return {"role": role, "files": files}
