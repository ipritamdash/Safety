"""Failure ownership in bounded launchers, without remote allocation."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("suffix", ["", "_v2", "_v3", "_v4", "_v5", "_v6", "_v7"])
def test_primary_failure_survives_evidence_and_commit_errors(tmp_path, monkeypatch, suffix):
    module = importlib.import_module("modal_dflash_native_binding_run" + suffix)
    stage = tmp_path / "stage"
    stage.mkdir()
    data = json.dumps({"sources": {}, "assets": {}}).encode()
    (stage / "contract.json").write_bytes(data)
    output = tmp_path / "output"
    real_path = Path
    monkeypatch.setattr(
        module,
        "Path",
        lambda value: (
            stage
            if value == "/opt/native-binding"
            else output
            if value == "/data"
            else real_path(value)
        ),
    )
    primary = RuntimeError("native execution failed")

    def run(*args, **kwargs):
        # Simulate a failed write by occupying the immutable evidence filename.
        (output / "run" / "failure-override.json").mkdir()
        raise primary

    def commit():
        raise OSError("volume commit failed")

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            Volume=SimpleNamespace(from_name=lambda name: SimpleNamespace(commit=commit))
        ),
    )
    monkeypatch.setitem(sys.modules, "dflash_native_forward_runtime", SimpleNamespace(run=run))
    original_path = sys.path[:]
    try:
        with pytest.raises(RuntimeError) as caught:
            module.execute(hashlib.sha256(data).hexdigest(), "run")
        assert caught.value is primary
        notes = getattr(primary, "__notes__", [])
        assert len(notes) == 2
        assert "Failure evidence write failed" in notes[0]
        assert "Final evidence commit failed" in notes[1]
        assert not (output / "run" / "launcher-status.json").exists()
    finally:
        sys.path[:] = original_path
