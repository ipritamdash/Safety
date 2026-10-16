"""Stdlib-only pre-import preparation for an SSD campaign worker.

This is a preparation primitive, not a production worker or authenticator. The
host must authenticate the exact document hash and qualified image independently.
Source trees are verified in place: no path rewriting and no Git metadata removal.
Inputs must already be materialized regular files; HF symlinks are not accepted.
The platform must enforce a hard deadline and read-only source mounts. chmod is
not a security boundary. A trusted dispatcher must carry started_monotonic into
all subsequent import/provenance/model work, never restart the worker clock.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import time
import traceback
from contextlib import suppress
from pathlib import Path, PurePosixPath


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _check_deadline(started: float, seconds: float) -> None:
    if time.monotonic() - started >= seconds:
        raise TimeoutError("bootstrap deadline exhausted")


def _absolute_root(value: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("absolute canonical root required")
    root = Path(value)
    if root != root.resolve(strict=True) or not root.is_dir():
        raise ValueError("root must be a canonical directory without symlink aliases")
    return root


def _inventory(entries: list) -> dict:
    if not isinstance(entries, list) or not entries:
        raise ValueError("nonempty inventory required")
    indexed = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise ValueError("invalid inventory entry")
        name = entry["path"]
        if (
            not isinstance(name, str)
            or not name
            or PurePosixPath(name).is_absolute()
            or PurePosixPath(name).as_posix() != name
            or any(part in {".", ".."} for part in name.split("/"))
            or name in indexed
            or type(entry["size"]) is not int
            or entry["size"] < 0
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("invalid or duplicate inventory entry")
        indexed[name] = entry
    return indexed


def _files(root: Path, started: float, seconds: float) -> set[str]:
    found = set()
    for directory, directories, files in os.walk(root, followlinks=False):
        _check_deadline(started, seconds)
        for name in directories + files:
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("inventory contains a symlink or special file")
            found.add(path.relative_to(root).as_posix())
    return found


def _verify_or_copy(
    root: Path, entries: list, started: float, seconds: float, destination: Path | None = None
) -> dict:
    indexed = _inventory(entries)
    if _files(root, started, seconds) != set(indexed):
        raise ValueError("file set differs from frozen inventory")
    total = 0
    for name, entry in sorted(indexed.items()):
        _check_deadline(started, seconds)
        path = root / name
        # O_NOFOLLOW also rejects a last-component link introduced after the walk.
        # Protection from concurrent ancestor replacement requires immutable mounts.
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        output = None
        try:
            with os.fdopen(descriptor, "rb") as source:
                metadata = os.fstat(source.fileno())
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != entry["size"]:
                    raise ValueError("file type or size differs from frozen inventory")
                if destination is not None:
                    target = destination / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    output = target.open("xb")
                checksum = hashlib.sha256()
                size = 0
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    _check_deadline(started, seconds)
                    checksum.update(chunk)
                    size += len(chunk)
                    if output is not None:
                        output.write(chunk)
                if checksum.hexdigest() != entry["sha256"] or size != entry["size"]:
                    raise ValueError("content differs from frozen inventory")
                if output is not None:
                    output.flush()
                    os.fsync(output.fileno())
        finally:
            if output is not None:
                output.close()
        total += entry["size"]
    _check_deadline(started, seconds)
    return {"files": len(indexed), "bytes_hashed": total}


def _unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def prepare_runtime(
    document_json: str,
    expected_document_sha256: str,
    evidence_directory: str,
    work_seconds: float = 2400,
    *,
    started_monotonic: float | None = None,
) -> dict:
    """Verify frozen source, stage models, retain evidence before project import.

    All arguments are primitives, avoiding pickle-triggered project imports.
    document schema: source -> {name: {root, files}}, models ->
    {base|drafter: {root, destination, revision, files}}. Destinations must be
    absent private snapshot directories, already matching the frozen config.
    The expected hash is SHA256 of exact UTF-8 document bytes, supplied over an
    independently authenticated host channel. No receipt here attests identity.
    A failed attempt retains partial staging and cannot be automatically resumed.
    """
    entered = time.monotonic()
    started = entered if started_monotonic is None else started_monotonic
    if type(started) not in (int, float) or not math.isfinite(started) or started > entered:
        raise ValueError("invalid worker monotonic start")
    if type(work_seconds) not in (int, float) or not math.isfinite(work_seconds):
        raise ValueError("finite work_seconds required")
    if not 0 < work_seconds <= 2400:
        raise ValueError("work_seconds must be within 2400")
    if not isinstance(evidence_directory, str) or not Path(evidence_directory).is_absolute():
        raise ValueError("absolute evidence directory required")
    evidence = Path(evidence_directory)
    # Reject any known input overlap before writing even the first evidence
    # byte. An invalid root alias is resolved for this preflight and rejected
    # later by _absolute_root; it must not bypass the overlap check.
    if type(document_json) is not str:
        raise ValueError("plain bootstrap document required")
    candidate = json.loads(document_json, object_pairs_hook=_unique_object)
    if type(candidate) is not dict or set(candidate) != {"source", "models"}:
        raise ValueError("bootstrap source and models required before evidence write")
    for section in ("source", "models"):
        entries = candidate[section]
        if type(entries) is not dict or not entries:
            raise ValueError("bootstrap input roots required before evidence write")
        for item in entries.values():
            if type(item) is not dict or type(item.get("root")) is not str:
                raise ValueError("bootstrap input root required before evidence write")
            root = Path(item["root"])
            if not root.is_absolute():
                raise ValueError("absolute bootstrap input root required")
            root = root.resolve(strict=True)
            if evidence.resolve().is_relative_to(root) or root.is_relative_to(evidence.resolve()):
                raise ValueError("evidence directory overlaps frozen input")
    evidence.mkdir(parents=True, exist_ok=False)
    _write(evidence / "bootstrap_started.json", {"started_monotonic": started})
    try:
        if not isinstance(document_json, str) or not isinstance(expected_document_sha256, str):
            raise ValueError("primitive document and expected hash required")
        document_hash = hashlib.sha256(document_json.encode("utf-8")).hexdigest()
        if document_hash != expected_document_sha256:
            raise ValueError("bootstrap document hash mismatch")
        document = json.loads(document_json, object_pairs_hook=_unique_object)
        if not isinstance(document, dict) or set(document) != {"source", "models"}:
            raise ValueError("invalid bootstrap document")
        if not isinstance(document["source"], dict) or not document["source"]:
            raise ValueError("complete source inventories required")
        if not isinstance(document["models"], dict) or set(document["models"]) != {
            "base",
            "drafter",
        }:
            raise ValueError("both model inventories required")
        guarded_imports = (
            "specdec_robustness",
            "utils",
            "fastchat",
            "transformers",
        )
        if any(
            name == guarded or name.startswith(guarded + ".")
            for name in sys.modules
            for guarded in guarded_imports
        ):
            raise ValueError("project imported before bootstrap verification")
        # Preflight all staging destinations before touching any tree. Otherwise
        # staging could invalidate a source root whose inventory already passed.
        input_roots = [
            _absolute_root(item["root"])
            for item in list(document["source"].values()) + list(document["models"].values())
        ]
        destinations = []
        for model in document["models"].values():
            value = model["destination"]
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError("absolute model destination required")
            destination = Path(value)
            if destination != destination.resolve():
                raise ValueError("canonical destination required")
            for other in input_roots + destinations + [evidence.resolve()]:
                if destination.is_relative_to(other) or other.is_relative_to(destination):
                    raise ValueError("staging destination overlaps input or evidence")
            destinations.append(destination)
        sys.dont_write_bytecode = True
        source_receipts = {}
        for key, source in document["source"].items():
            if not isinstance(source, dict) or set(source) != {"root", "files"}:
                raise ValueError("invalid source root document")
            root = _absolute_root(source["root"])
            source_receipts[key] = _verify_or_copy(root, source["files"], started, work_seconds)
        model_receipts = {}
        for role, model in document["models"].items():
            if not isinstance(model, dict) or set(model) != {
                "root",
                "destination",
                "revision",
                "files",
            }:
                raise ValueError("invalid model document")
            revision = model["revision"]
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("exact model revision required")
            root = _absolute_root(model["root"])
            destination_value = model["destination"]
            if not isinstance(destination_value, str) or not Path(destination_value).is_absolute():
                raise ValueError("absolute model destination required")
            destination = Path(destination_value)
            if (
                root.name != revision
                or root.parent.name != "snapshots"
                or destination.name != revision
                or destination.parent.name != "snapshots"
                or destination != destination.resolve()
                or destination.is_relative_to(root)
                or root.is_relative_to(destination)
            ):
                raise ValueError("model roots must preserve disjoint canonical snapshot paths")
            destination.mkdir(parents=True, exist_ok=False)
            model_receipts[role] = _verify_or_copy(
                root, model["files"], started, work_seconds, destination
            )
            _verify_or_copy(destination, model["files"], started, work_seconds)
            for directory, _directories, files in os.walk(destination, topdown=False):
                for name in files:
                    (Path(directory) / name).chmod(0o444)
                Path(directory).chmod(0o555)
        _check_deadline(started, work_seconds)
        result = {
            "document_sha256": document_hash,
            "started_monotonic": started,
            "deadline_monotonic": started + work_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "source": source_receipts,
            "models": model_receipts,
            "status": "preparation_complete",
            "identity_authenticated": False,
        }
        _write(evidence / "bootstrap_prepared.json", result)
        _check_deadline(started, work_seconds)
        return result
    except BaseException as error:
        # A full disk may also defeat the failure write; preserve the original
        # exception and the already published started record in that case.
        with suppress(BaseException):
            _write(
                evidence / "bootstrap_failure.json",
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": time.monotonic() - started,
                },
            )
        raise
