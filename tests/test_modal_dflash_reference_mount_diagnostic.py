"""Filesystem mount-layout witnesses; no Modal/API/model execution."""

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    spec = importlib.util.spec_from_file_location(
        "reference_diagnostic_cpu", "scripts/modal_dflash_reference_mount_diagnostic.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(m, tmp_path, monkeypatch):
    root = tmp_path / "reference" / "dflash-bracketed-results" / m.RUN
    root.mkdir(parents=True)
    (root / "batch").mkdir()
    (root / "batch/row").write_bytes(b"raw")
    data = json.dumps(
        [dict(path="batch/row", size=3, sha256=hashlib.sha256(b"raw").hexdigest())]
    ).encode()
    monkeypatch.setattr(m, "MANIFEST_SHA256", hashlib.sha256(data).hexdigest())
    return root, data


def test_legitimate_mount_layout_full_inventory(m, tmp_path, monkeypatch):
    root, data = fixture(m, tmp_path, monkeypatch)
    result = m.inspect(root, data, deadline=time.monotonic() + 5)
    assert result["status"] == "diagnostic_collection_complete"
    assert result["failures"] == []
    assert result["inventory"] == dict(expected=1, observed=1, missing=[], extra=[])
    assert result["ancestor_observations"][0]["ancestors"]


@pytest.mark.parametrize("kind", ["member", "internal", "mount"])
def test_symlink_predicate_precisely_retained_not_bypassed(m, tmp_path, monkeypatch, kind):
    root, data = fixture(m, tmp_path, monkeypatch)
    if kind == "member":
        (root / "batch/row").unlink()
        target = tmp_path / "target"
        target.write_bytes(b"raw")
        (root / "batch/row").symlink_to(target)
    elif kind == "internal":
        (root / "batch").rename(root / "realbatch")
        (root / "batch").symlink_to(root / "realbatch", target_is_directory=True)
    else:
        mount = root.parents[1]
        actual = tmp_path / "actual-mount"
        mount.rename(actual)
        mount.symlink_to(actual, target_is_directory=True)
    result = m.inspect(root, data, deadline=time.monotonic() + 5)
    assert result["failures"] == ["batch/row"]
    predicates = result["members"][0]["predicates"]
    assert predicates["member_symlink"] if kind == "member" else predicates["ancestor_symlinks"]


def test_missing_member_and_expired_deadline_preserved(m, tmp_path, monkeypatch):
    root, data = fixture(m, tmp_path, monkeypatch)
    (root / "batch/row").unlink()
    result = m.inspect(root, data, deadline=time.monotonic() + 5)
    assert result["members"][0]["predicates"]["member_nonfile"]
    assert result["inventory"]["missing"] == ["batch/row"]
    result = m.inspect(root, data, deadline=0)
    assert result["status"] == "diagnostic_failed" and result["error_type"] == "TimeoutError"


def test_corrupt_manifest_and_missing_approval_fail(m):
    with pytest.raises(ValueError, match="manifest differs"):
        m.inspect(Path("/reference"), b"[]", deadline=time.monotonic() + 5)
    with pytest.raises(ValueError, match="approval"):
        m.execute(False)
