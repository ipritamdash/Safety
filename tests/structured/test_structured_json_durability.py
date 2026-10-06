"""Atomic, durable JSON metadata/status writes in structured_prompt_measurement.write()."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "spm_durability", ROOT / "scripts/structured_prompt_measurement.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

VALUE = {"b": [1, 2.5, None], "a": "é☃", "status": "running"}
OLD = {"status": "previous"}


def legacy_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def seed(tmp_path):
    path = tmp_path / "status.json"
    path.write_bytes(legacy_bytes(OLD))
    return path


def leftovers(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.name != "status.json")


def test_bytes_identical_to_previous_format(tmp_path):
    path = tmp_path / "status.json"
    m.write(path, VALUE)
    assert path.read_bytes() == legacy_bytes(VALUE)
    m.write(path, OLD)  # replacing an existing file
    assert path.read_bytes() == legacy_bytes(OLD)
    assert leftovers(tmp_path) == []


def test_serialization_failure_touches_no_file(tmp_path):
    path = seed(tmp_path)
    with pytest.raises(ValueError):
        m.write(path, {"x": float("nan")})
    assert path.read_bytes() == legacy_bytes(OLD)
    assert leftovers(tmp_path) == []


def test_interrupted_write_keeps_previous_file(tmp_path, monkeypatch):
    path = seed(tmp_path)
    real_open = Path.open

    class Interrupted(BaseException):
        pass

    def opener(self, mode="r", *a, **k):
        stream = real_open(self, mode, *a, **k)
        if "x" in mode:

            def boom(data):
                stream.__class__.write(stream, data[: len(data) // 2])
                raise Interrupted()

            stream.write = boom
        return stream

    monkeypatch.setattr(Path, "open", opener)
    with pytest.raises(Interrupted):
        m.write(path, VALUE)
    assert path.read_bytes() == legacy_bytes(OLD)
    assert leftovers(tmp_path) == []


def test_fsync_precedes_replace_and_directory_is_synced(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    calls = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(
        m.os,
        "fsync",
        lambda fd: (calls.append(("fsync", stat.S_ISDIR(os.fstat(fd).st_mode))), real_fsync(fd))[
            1
        ],
    )
    monkeypatch.setattr(
        m.os, "replace", lambda a, b: (calls.append(("replace", None)), real_replace(a, b))[1]
    )
    m.write(path, VALUE)
    assert calls == [("fsync", False), ("replace", None), ("fsync", True)]


def test_fsync_failure_keeps_previous_file(tmp_path, monkeypatch):
    path = seed(tmp_path)
    monkeypatch.setattr(m.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(5, "fsync failed")))
    with pytest.raises(OSError, match="fsync failed"):
        m.write(path, VALUE)
    assert path.read_bytes() == legacy_bytes(OLD)
    assert leftovers(tmp_path) == []


def test_replace_failure_keeps_previous_file(tmp_path, monkeypatch):
    path = seed(tmp_path)
    monkeypatch.setattr(
        m.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError(18, "replace failed"))
    )
    with pytest.raises(OSError, match="replace failed"):
        m.write(path, VALUE)
    assert path.read_bytes() == legacy_bytes(OLD)
    assert leftovers(tmp_path) == []


def test_cleanup_failure_preserves_primary_error(tmp_path, monkeypatch):
    path = seed(tmp_path)
    monkeypatch.setattr(
        m.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError(18, "replace failed"))
    )
    monkeypatch.setattr(
        Path,
        "unlink",
        lambda self, missing_ok=False: (_ for _ in ()).throw(PermissionError("unlink failed")),
    )
    with pytest.raises(OSError, match="replace failed") as info:
        m.write(path, VALUE)
    assert not isinstance(info.value, PermissionError)
    notes = getattr(info.value, "__notes__", [])
    assert any("unlink failed" in n for n in notes)
    assert path.read_bytes() == legacy_bytes(OLD)
