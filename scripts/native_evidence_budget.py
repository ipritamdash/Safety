"""Shared, conservative prewrite reservations for owned Python evidence writers.

Install in every owned Python process before creating evidence. Native subprocess
logs must use ``drain``; passing a file descriptor directly to a child bypasses
Python and is deliberately outside this API. Reservations are never refunded,
even after short writes, failed writes, overwrites or deletion.
"""

from __future__ import annotations

import builtins
import fcntl
import hashlib
import io
import json
import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, cast

_OPEN = builtins.open
_IO_OPEN = io.open
_IMPORT = builtins.__import__
_OS_OPEN = os.open
_OS_WRITE = os.write
_OS_CLOSE = os.close
_LOCK = threading.RLock()
_ROOT: Path | None = None
_LIMIT = 0
_LEDGER: Path | None = None
_FDS: set[int] = set()
_TORCH_SAVE: Any = None
_EMERGENCY = threading.local()


class EvidenceBudgetExceeded(OSError):
    """The immutable byte reservation cannot accommodate another write."""


def reserve(count: int) -> None:
    if type(count) is not int or count < 0 or _ROOT is None or _LEDGER is None:
        raise ValueError("installed evidence budget and nonnegative byte count required")
    with (
        _LOCK,
        _OPEN(
            _OS_OPEN(_LEDGER, os.O_RDWR | os.O_CREAT, 0o600),
            "r+b",
            buffering=0,
        ) as stream,
    ):
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            stream.seek(0)
            raw = stream.read()
            value = (
                json.loads(raw) if raw else {"limit": _LIMIT, "reserved": 131072, "emergency": 0}
            )
            if value["limit"] != _LIMIT:
                raise ValueError("shared evidence byte limit differs")
            if getattr(_EMERGENCY, "active", False):
                if value.get("emergency", 0) + count > 126976:
                    raise EvidenceBudgetExceeded("emergency evidence reservation exhausted")
                value["emergency"] = value.get("emergency", 0) + count
            else:
                if value["reserved"] + count > _LIMIT:
                    raise EvidenceBudgetExceeded("shared evidence byte reservation exhausted")
                value["reserved"] += count
            data = json.dumps(value, sort_keys=True).encode()
            stream.seek(0)
            stream.write(data)
            stream.truncate()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def owned(path: Any) -> bool:
    if _ROOT is None or isinstance(path, int):
        return isinstance(path, int) and path in _FDS
    try:
        candidate = Path(os.fsdecode(path)).resolve()
        return candidate.is_relative_to(_ROOT)
    except (TypeError, ValueError):
        return False


class Writer:
    def __init__(self, stream: Any):
        self.stream = stream
        _FDS.add(stream.fileno())

    def write(self, data: Any) -> Any:
        raw = data.encode(self.stream.encoding or "utf-8") if isinstance(data, str) else data
        position = self.stream.tell()
        size = os.fstat(self.stream.fileno()).st_size
        reserve(len(raw) + max(0, position - size))
        return self.stream.write(data)

    def close(self) -> None:
        _FDS.discard(self.stream.fileno())
        self.stream.close()

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def truncate(self, size: int | None = None) -> int:
        end = self.stream.tell() if size is None else size
        here = self.stream.tell()
        self.stream.seek(0, 2)
        old = self.stream.tell()
        self.stream.seek(here)
        reserve(max(0, end - old))
        return int(self.stream.truncate(size))

    def __getattr__(self, key: str) -> Any:
        if key in ("buffer", "raw"):
            return Writer(getattr(self.stream, key))
        return getattr(self.stream, key)

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, kind: Any, error: BaseException | None, traceback: Any) -> None:
        try:
            self.close()
        except BaseException as secondary:
            if error is None:
                raise
            error.__dict__.setdefault("__notes__", []).append(
                "secondary evidence close failure: " + repr(secondary)
            )
        return None

    def __iter__(self) -> Any:
        return iter(self.stream)


def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
    writable = any(c in mode for c in "wax+") and owned(file)
    if writable:
        reserve(4096)
    stream = _OPEN(file, mode, *args, **kwargs)
    return Writer(stream) if writable else stream


def guarded_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
    writable = bool(flags & (os.O_WRONLY | os.O_RDWR)) and owned(path)
    if writable:
        reserve(4096)
    fd = _OS_OPEN(path, flags, *args, **kwargs)
    if writable:
        _FDS.add(fd)
    return fd


def guarded_os_write(fd: int, data: Any) -> int:
    if fd in _FDS:
        reserve(len(data) + max(0, os.lseek(fd, 0, os.SEEK_CUR) - os.fstat(fd).st_size))
    return _OS_WRITE(fd, data)


def guarded_os_close(fd: int) -> None:
    _FDS.discard(fd)
    _OS_CLOSE(fd)


def patch_torch() -> None:
    global _TORCH_SAVE
    module = sys.modules.get("torch")
    save = getattr(module, "save", None)
    if _TORCH_SAVE is not None or not callable(save):
        return
    _TORCH_SAVE = save

    def bounded_save(obj: Any, file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, os.PathLike)) and owned(file):
            with guarded_open(file, "wb") as stream:
                return save(obj, stream, *args, **kwargs)
        return save(obj, file, *args, **kwargs)

    cast(Any, module).save = bounded_save


def guarded_import(*args: Any, **kwargs: Any) -> Any:
    result = _IMPORT(*args, **kwargs)
    patch_torch()
    return result


def install(root: Path, limit: int) -> None:
    global _ROOT, _LIMIT, _LEDGER
    if type(limit) is not int or limit < 131072:
        raise ValueError("positive evidence budget including metadata reserve required")
    root = root.resolve(strict=True)
    if _ROOT is not None and (root != _ROOT or limit != _LIMIT):
        raise ValueError("process evidence budget already bound to another run")
    _ROOT, _LIMIT = root, limit
    _LEDGER = Path("/tmp") / (
        "specdec-evidence-budget-" + hashlib.sha256(str(root).encode()).hexdigest()
    )
    reserve(0)
    builtins.open = guarded_open
    io.open = guarded_open
    os.open = guarded_os_open
    os.write = guarded_os_write
    os.close = guarded_os_close
    builtins.__import__ = guarded_import
    patch_torch()
    os.environ["SPECDEC_EVIDENCE_ROOT"] = str(root)
    os.environ["SPECDEC_EVIDENCE_LIMIT"] = str(limit)


def install_from_environment() -> None:
    if "SPECDEC_EVIDENCE_ROOT" in os.environ:
        install(
            Path(os.environ["SPECDEC_EVIDENCE_ROOT"]), int(os.environ["SPECDEC_EVIDENCE_LIMIT"])
        )


def snapshot() -> dict[str, Any]:
    """Read the actual shared reservation state without consuming another write."""
    if _LEDGER is None:
        raise ValueError("evidence budget not installed")
    with _OPEN(_LEDGER, "rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        try:
            result = json.loads(stream.read())
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
    return dict(
        result,
        root=str(_ROOT),
        conservative_no_refunds=True,
        snapshot_precedes_its_own_reserved_publication=True,
    )


def drain(pipe: BinaryIO, destination: Path, errors: list[BaseException], stop: Any) -> None:
    """Drain a child pipe through reservations; stop its work on any write error."""
    stream = None
    try:
        stream = guarded_open(destination, "wb", buffering=0)
        while True:
            data = pipe.read(65536)
            if not data:
                break
            pending = memoryview(data)
            while pending:
                count = stream.write(pending)
                if type(count) is not int or not 0 < count <= len(pending):
                    raise OSError("owned log write made no valid progress")
                pending = pending[count:]
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        errors.append(error)
    finally:
        # Retain late close failures and the original write failure in order;
        # never let an exception escape only in this background drain thread.
        for resource in (stream, pipe):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as error:
                    errors.append(error)
        if errors:
            try:
                stop()
            except BaseException as error:
                errors.append(error)


@contextmanager
def emergency() -> Iterator[None]:
    """Reserved126KiB for failure/cleanup records only, never scientific writes."""
    previous = getattr(_EMERGENCY, "active", False)
    _EMERGENCY.active = True
    try:
        yield
    finally:
        _EMERGENCY.active = previous
