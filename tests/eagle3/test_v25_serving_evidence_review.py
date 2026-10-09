"""Failed ownership/capture/evidence boundaries must stop the current native path."""

import importlib
import importlib.util
import json
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_existing_group_with_empty_roster_is_not_cleaned(tmp_path, monkeypatch):
    m = importlib.import_module("eagle3_search_lifecycle")
    life = m.Lifecycle.__new__(m.Lifecycle)
    clock = {"now": time.monotonic()}

    def now():
        clock["now"] += 30
        return clock["now"]

    life.deadline = clock["now"] + 100000
    life.platform_deadline = clock["now"] + 200000
    life.output, life.phase, life.package = tmp_path, "test", None
    server = SimpleNamespace(pid=12345, wait=lambda **kw: 0)
    life.server, life.session = server, object()
    life.log = SimpleNamespace(close=lambda: None)
    life.idle_seq = life.cleanup_seq = 0
    monkeypatch.setattr(m.time, "monotonic", now)
    monkeypatch.setattr(m.os, "killpg", lambda *a: None)
    monkeypatch.setattr(m, "group_member_states", lambda pid: ([], []))
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **kw:
                        SimpleNamespace(stdout="", stderr="", returncode=0))
    with pytest.raises(RuntimeError, match="owned.*(unverified|remain|ambiguous)"):
        life.stop()
    assert life.server is server and life.phase == "test"
    cleanup = json.loads((tmp_path / "cleanup-test-0000.json").read_text())
    assert cleanup["group_killed"] is False


@pytest.mark.parametrize("content", ["broken", "42 (worker) Z 7", "42 (worker) Z 7 x"])
def test_group_parser_rejects_unreadable_or_malformed_state(tmp_path, monkeypatch, content):
    m = importlib.import_module("eagle3_search_lifecycle")
    folder = tmp_path / "42"
    folder.mkdir()
    (folder / "stat").write_text(content)
    actual_path = Path
    monkeypatch.setattr(m, "Path", lambda value: tmp_path if value == "/proc"
                        else actual_path(value))
    with pytest.raises(ValueError):
        m.group_member_states(12345)


def test_group_parser_does_not_ignore_permission_error(tmp_path, monkeypatch):
    m = importlib.import_module("eagle3_search_lifecycle")
    folder = tmp_path / "42"
    folder.mkdir()
    path = folder / "stat"
    path.write_text("42 (worker) S 7 12345")
    actual_read = Path.read_text

    def read(self, *a, **kw):
        if self == path:
            raise PermissionError("process ownership unreadable")
        return actual_read(self, *a, **kw)

    actual_path = Path
    monkeypatch.setattr(m, "Path", lambda value: tmp_path if value == "/proc"
                        else actual_path(value))
    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(PermissionError, match="ownership unreadable"):
        m.group_member_states(12345)


def test_required_capture_attachment_fails_before_first_model_work(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "v25_observer_required", "scripts/eagle3_baseline_observer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    primary = ValueError("native model capture source differs")
    calls = []

    class Worker:
        def __init__(self):
            calls.append("init")

        def forward_batch_generation(self, batch):
            calls.append("forward")

        def verify(self, batch):
            calls.append("verify")

    def attach(*a):
        raise primary

    monkeypatch.setenv("SPECDEC_EAGLE3_TENSORS", str(tmp_path))
    monkeypatch.setenv("SPECDEC_NATIVE_WORK_LEDGER", str(tmp_path / "work.jsonl"))
    monkeypatch.setitem(sys.modules, "eagle3_native_tensor_capture", SimpleNamespace(attach=attach))
    records = []
    monkeypatch.setattr(m, "record", lambda stage, payload: records.append((stage, payload)))
    m.bind(SimpleNamespace(__name__="sglang.srt.speculative.eagle_worker_v2", EAGLEWorkerV2=Worker))
    with pytest.raises(ValueError) as caught:
        Worker()
    assert caught.value is primary
    assert calls == ["init"]
    assert any(stage == "observer_contract_failure" for stage, _ in records)


def test_evidence_writer_close_error_preserves_body_failure(monkeypatch):
    m = importlib.import_module("native_evidence_budget")
    primary = ValueError("tensor serialization failed")

    def close():
        raise OSError("close failed")

    stream = SimpleNamespace(fileno=lambda: 999987, close=close)
    with pytest.raises(ValueError) as caught, m.Writer(stream):
        raise primary
    assert caught.value is primary
    assert any("close failed" in note for note in primary.__notes__)
    assert 999987 not in m._FDS


def test_phase_receipt_matches_declared_startup_warmup_policy(tmp_path):
    m = importlib.import_module("eagle3_search_lifecycle")
    life = SimpleNamespace(source_pins={}, native_pins={}, checkpoint_receipts={},
                           server_config={"skip_server_warmup": True})
    session = m.Session(life, "speculative", "phase", tmp_path)
    assert session.receipt["startup_warmup_policy"] == "skipped-declared-resolved-server-arg"


def test_transport_scan_error_still_stops_owned_live_child_and_checks_gpu(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "v25_scan_failure", "scripts/modal_eagle3_native_prototype_v25.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    io = importlib.import_module("native_evidence_io")
    calls = []
    scans = 0
    primary = PermissionError("cannot inspect process tree")
    state = {"running": True}

    def descendants(pid):
        nonlocal scans
        scans += 1
        if scans == 1:
            return {}
        raise primary

    def killpg(pid, sig):
        calls.append((pid, sig))
        state["running"] = False

    def wait(**kw):
        calls.append("wait")
        assert not state["running"]
        return -signal.SIGKILL

    process = SimpleNamespace(pid=45678, stderr=object(), returncode=-signal.SIGKILL,
                              poll=lambda: None if state["running"] else -signal.SIGKILL,
                              wait=wait)
    monkeypatch.setattr(m, "descendants", descendants)
    monkeypatch.setattr(m, "subreaper", lambda value: 0)
    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m, "gpu_idle", lambda *a: calls.append("gpu") or {})
    monkeypatch.setattr(io, "Log", lambda *a, **kw:
                        SimpleNamespace(check=lambda: None, close=lambda: calls.append("log")))
    with pytest.raises(PermissionError) as caught:
        m.run_child(tmp_path, tmp_path, time.monotonic())
    assert caught.value is primary
    assert calls[:3] == [(45678, signal.SIGKILL), "wait", "gpu"]
    assert calls.count("log") == 2
    receipt = m.load((tmp_path / "process-cleanup.json").read_bytes())
    assert receipt["errors"]
