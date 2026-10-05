"""End-to-end metadata-write failure controls for structured_prompt_measurement.run()/capture().

Faults are injected below write() (at os.replace / os.fsync), so the real atomic helper runs.
Each test checks that the primary request error survives, previously committed JSON stays
parseable, no temporary files remain, and success is never recorded.
"""

from __future__ import annotations

import importlib.util
import json
import os
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest


def run_fixture(monkeypatch, tmp_path, **kwargs):
    spec = importlib.util.spec_from_file_location(
        "structured_metadata_e2e_fixture", "tests/test_structured_prompt_measurement.py"
    )
    existing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(existing)
    return existing.run_fixture(monkeypatch, tmp_path, **kwargs)


def fail_replace(monkeypatch, m, predicate, error):
    """Fail os.replace for staged JSON matching predicate(target_name, staged_value)."""
    real = os.replace
    hits = []

    def replace(source, target):
        target = Path(target)
        if str(Path(source).name).endswith(".tmp"):
            value = json.loads(Path(source).read_bytes())
            if predicate(target.name, value):
                hits.append(target.name)
                raise error
        return real(source, target)

    monkeypatch.setattr(m.os, "replace", replace)
    return hits


def assert_committed_json_intact(root: Path) -> None:
    assert not [p for p in root.rglob("*.tmp")], "temporary files left behind"
    for path in root.rglob("*.json"):
        json.loads(path.read_text())


def test_request_error_survives_failed_status_write(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path, capture_failure=True)
    fault = OSError(28, "CPU status replace fault")
    hits = fail_replace(
        monkeypatch,
        m,
        lambda name, v: name == "status.json" and "failed" in v.get("attempts", {}).values(),
        fault,
    )
    output = tmp_path / "out"
    with pytest.raises(RuntimeError, match="native fault"):
        m.run(frozen, output)
    assert hits  # the failed-attempt status write was really attempted and faulted
    assert "stop" in order and "restore" in order
    assert_committed_json_intact(output)
    status = json.loads((output / "status.json").read_text())
    # Last committed status precedes the faulted writes; it never claims success.
    assert status["status"] != "measurement_collection_complete"
    assert "attempting" in status["attempts"].values()
    assert not (output / "summary.json").exists()


def test_rows_write_failure_fails_run_and_keeps_previous_rows(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)
    fault = OSError(5, "CPU rows replace fault")
    hits = fail_replace(monkeypatch, m, lambda name, v: name == "rows.json" and len(v) == 3, fault)
    output = tmp_path / "out"
    with pytest.raises(OSError, match="rows replace fault") as caught:
        m.run(frozen, output)
    assert caught.value is fault and hits == ["rows.json"]
    assert "restore" in order
    assert_committed_json_intact(output)
    assert len(json.loads((output / "rows.json").read_text())) == 2
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and "rows replace fault" in status["error"]
    assert not (output / "summary.json").exists()


def test_final_status_write_failure_keeps_primary_and_never_claims_success(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path, capture_failure=True)
    fault = OSError(28, "CPU final status fault")
    fail_replace(
        monkeypatch, m, lambda name, v: name == "status.json" and v.get("status") == "failed", fault
    )
    output = tmp_path / "out"
    with pytest.raises(RuntimeError, match="native fault"):
        m.run(frozen, output)
    assert_committed_json_intact(output)
    assert json.loads((output / "status.json").read_text())["status"] != (
        "measurement_collection_complete"
    )


def test_summary_fsync_failure_records_failure_not_success(monkeypatch, tmp_path):
    m, frozen, _ = run_fixture(monkeypatch, tmp_path)
    real = os.fsync
    fault = OSError(5, "CPU summary fsync fault")

    def fsync(fd):
        if os.readlink(f"/proc/self/fd/{fd}").split("/")[-1].startswith(".summary.json."):
            raise fault
        return real(fd)

    monkeypatch.setattr(m.os, "fsync", fsync)
    output = tmp_path / "out"
    with pytest.raises(OSError, match="summary fsync fault"):
        m.run(frozen, output)
    assert_committed_json_intact(output)
    assert not (output / "summary.json").exists()
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and "summary fsync fault" in status["error"]


def test_capture_http_metadata_failure_keeps_http_primary(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "structured_metadata_e2e_capture", "scripts/structured_prompt_measurement.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    primary = HTTPError("http://127.0.0.1:30000/generate", 503, "busy", {}, BytesIO(b"partial"))
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: (_ for _ in ()).throw(primary))
    fault = OSError(28, "CPU http metadata fault")
    hits = fail_replace(monkeypatch, m, lambda name, v: name.endswith(".http.json"), fault)
    request = m.NativeGreedyRequest("cpu.req", (1, 2, 3), 32, 4107)
    with pytest.raises(HTTPError) as caught:
        m.capture(
            request,
            speculative=False,
            destination=tmp_path / "cpu.req",
            deadline=m.time.monotonic() + 30,
            prompt_index=0,
            variant="clean",
        )
    assert caught.value is primary and hits
    assert any("http metadata fault" in n for n in getattr(primary, "__notes__", []))
    assert (tmp_path / "cpu.req.body").read_bytes() == b"partial"
    assert not (tmp_path / "cpu.req.http.json").exists()
    assert_committed_json_intact(tmp_path)
