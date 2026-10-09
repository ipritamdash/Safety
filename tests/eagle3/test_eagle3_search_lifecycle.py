"""Injected lifecycle faults and owned-socket controls; no native model execution."""

import importlib
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_search_lifecycle")


def bare(m, tmp_path):
    life = m.Lifecycle.__new__(m.Lifecycle)
    life.deadline = time.monotonic() + 10
    life.platform_deadline = time.monotonic() + 20
    life.output = tmp_path
    life.phase = "phase1"
    life.package = tmp_path
    life.native_pins = {"source": "expected"}
    life.server = SimpleNamespace(pid=12345, wait=lambda **kw: 0, poll=lambda: None)
    life.log = SimpleNamespace(close=lambda: None)
    life.session = object()
    life.idle_seq = 0
    life.cleanup_seq = 0
    return life


def test_import_and_closure_are_package_free(monkeypatch):
    m = module(monkeypatch)
    names = m.required_sources()
    assert "scripts/eagle3_search_adapter.py" in names
    assert "scripts/eagle3_search_lifecycle.py" in names
    assert all((m.ROOT / n).is_file() for n in names)
    assert "sglang" not in sys.modules


def test_constructor_rejects_unbounded_work_or_missing_closure(monkeypatch, tmp_path):
    m = module(monkeypatch)
    now = time.monotonic()
    with pytest.raises(ValueError, match="deadline"):
        m.Lifecycle(
            target=tmp_path,
            draft=tmp_path,
            source_pins={},
            output=tmp_path / "out",
            deadline=now + 751,
            platform_deadline=now + 901,
        )
    with pytest.raises(ValueError, match="closure"):
        m.Lifecycle(
            target=tmp_path,
            draft=tmp_path,
            source_pins={},
            output=tmp_path / "out",
            deadline=now + 10,
            platform_deadline=now + 20,
        )


def test_environment_strips_observer_and_auth(monkeypatch):
    m = module(monkeypatch)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.setenv(key, "1")
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SPECDEC_EAGLE3_EVENTS", "wrong")
    env = m.environment()
    assert not any(k.startswith("SPECDEC_") for k in env)
    assert "bootstrap" not in env["PYTHONPATH"]
    monkeypatch.setenv("HF_TOKEN", "synthetic")
    with pytest.raises(ValueError, match="token-free"):
        m.environment()


def test_source_mismatch_archives_bytes_before_installed_model_lookup(monkeypatch, tmp_path):
    m = module(monkeypatch)
    root = tmp_path / "input-source"
    root.mkdir()
    (root / "x.py").write_bytes(b"actual changed bytes")
    life = bare(m, tmp_path)
    life.prepared = False
    life.source_pins = {"x.py": "incorrect"}
    monkeypatch.setattr(m, "ROOT", root)
    monkeypatch.setattr(m, "environment", lambda: {})
    monkeypatch.setattr(m.importlib.util, "find_spec", lambda *a: pytest.fail("native lookup"))
    with pytest.raises(ValueError, match="source identity"):
        life.prepare()
    assert (tmp_path / "source/x.py").read_bytes() == b"actual changed bytes"


def test_lingering_descendants_are_killed_after_parent_exit(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    events = []

    def killpg(pid, sig):
        events.append(sig)
        if sig == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m.baseline, "guard_sources", lambda *a: life.native_pins)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", stderr="", returncode=0)
    )
    life.stop()
    assert events[:2] == [signal.SIGTERM, signal.SIGKILL]
    assert life.server is None and life.phase is None
    evidence = json.loads((tmp_path / "cleanup-phase1-0000.json").read_bytes())
    assert evidence["group_killed"]
    assert list(tmp_path.glob("gpu-idle-*.json"))


def test_kill_source_query_failures_preserve_first_and_attempt_all(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    primary = OSError("kill failed")
    called = []

    def killpg(*a):
        called.append("kill")
        raise primary

    def guard(*a):
        called.append("source")
        raise RuntimeError("source failed")

    def query(*a, **kw):
        called.append("gpu")
        raise RuntimeError("query failed")

    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m.baseline, "guard_sources", guard)
    monkeypatch.setattr(m.subprocess, "run", query)
    with pytest.raises(OSError) as raised:
        life.stop()
    assert raised.value is primary
    assert "source" in called and "gpu" in called
    assert life.server is not None and life.phase == "phase1"
    assert len(getattr(primary, "__notes__", [])) >= 2


def test_expired_work_still_kills_then_fails_without_next_phase(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    life.deadline = time.monotonic() - 1
    events = []

    def killpg(pid, sig):
        events.append(sig)
        if sig == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m.baseline, "guard_sources", lambda *a: life.native_pins)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", stderr="", returncode=0)
    )
    with pytest.raises(TimeoutError):
        life.stop()
    assert signal.SIGKILL in events and life.phase == "phase1"


def test_partial_start_failure_cleanup_retains_native_primary(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    life.server = life.session = None
    life.phase = None
    life.target = tmp_path / "target"
    life.draft = tmp_path / "draft"
    life.prepare = lambda: None
    life.idle = lambda: None
    primary = RuntimeError("Popen failed")

    def popen(*a, **kw):
        raise primary

    cleanup = []
    life.stop = lambda: cleanup.append(True)
    monkeypatch.setattr(m, "environment", lambda: {})
    monkeypatch.setattr(m.subprocess, "Popen", popen)
    monkeypatch.setattr(
        m.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            stdout="NVIDIA H100, uuid, 81559", stderr="", returncode=0
        ),
    )
    with pytest.raises(RuntimeError) as raised:
        life.start("speculative", "newphase")
    assert raised.value is primary and cleanup == [True]
    assert (tmp_path / "newphase/command.json").exists()


def test_session_rejects_inactive_wrong_seed_and_duplicate_ids(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    life.source_pins = {}
    life.checkpoint_receipts = {}
    life.server_config = {}
    session = m.Session(life, "target", "phase1", tmp_path)
    life.session = session
    request = m.NativeGreedyRequest("r", (1,), 32, 1)
    with pytest.raises(ValueError, match="request"):
        session.generate(request, life.deadline)
    request = m.NativeGreedyRequest("r", (1,), 32, 0)
    monkeypatch.setattr(m, "http_request", lambda *a, **kw: m.adapter.RawResult(200, b"{}", 0.1))
    session.generate(request, life.deadline)
    with pytest.raises(ValueError, match="repeated"):
        session.generate(request, life.deadline)
    life.session = None
    with pytest.raises(RuntimeError, match="outside"):
        session.generate(request, life.deadline)


def test_real_trickled_headers_absolute_deadline(monkeypatch, tmp_path):
    m = module(monkeypatch)
    listener = socket.socket()
    try:
        listener.bind(("127.0.0.1", 0))
    except PermissionError:
        listener.close()
        pytest.skip("sandbox blocks localhost listener")
    listener.listen(1)
    port = listener.getsockname()[1]
    done = threading.Event()

    def serve():
        try:
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                for byte in b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n":
                    if done.wait(0.015):
                        break
                    try:
                        connection.sendall(bytes([byte]))
                    except OSError:
                        break
        finally:
            listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    original = m.http.client.HTTPConnection
    monkeypatch.setattr(
        m.http.client,
        "HTTPConnection",
        lambda host, native_port, timeout: original(host, port, timeout=timeout),
    )
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            m.http_request(
                "GET", "/server_info", None, deadline=started + 0.05, output=tmp_path / "http"
            )
        assert time.monotonic() - started < 0.25
        assert (tmp_path / "http/response.body").exists()
        assert json.loads((tmp_path / "http/http.json").read_bytes())["error"]
    finally:
        done.set()
        thread.join(timeout=1)


def test_incomplete_chunked_body_retains_partial_and_primary(monkeypatch, tmp_path):
    m = module(monkeypatch)
    primary = m.http.client.IncompleteRead(b"partial", 12)

    def read(size):
        raise primary

    response = SimpleNamespace(status=200, read1=read, close=lambda: None)
    sock = SimpleNamespace(settimeout=lambda timeout: None, shutdown=lambda mode: None)
    conn = SimpleNamespace(
        sock=sock,
        connect=lambda: None,
        request=lambda *a, **kw: None,
        getresponse=lambda: response,
        close=lambda: None,
    )
    monkeypatch.setattr(m.http.client, "HTTPConnection", lambda *a, **kw: conn)
    with pytest.raises(m.http.client.IncompleteRead) as raised:
        m.http_request(
            "POST", "/generate", {}, deadline=time.monotonic() + 10, output=tmp_path / "http"
        )
    assert raised.value is primary
    assert (tmp_path / "http/response.body").read_bytes() == b"partial"


def test_idle_consuming_deadline_cannot_start_server(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    life.server = life.session = None
    life.phase = None
    life.prepare = lambda: None

    def idle():
        life.deadline = time.monotonic() - 1

    life.idle = idle
    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **kw: pytest.fail("started after expiry"))
    with pytest.raises(TimeoutError):
        life.start("target", "newphase")
    assert life.phase is None


def test_retry_cleanup_keeps_prior_failed_source_bytes(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)

    def killpg(pid, sig):
        if sig == 0:
            raise ProcessLookupError()

    attempts = []

    def guard(package, destination, deadline):
        attempts.append(destination)
        destination.mkdir()
        (destination / "actual.py").write_bytes(b"changed" if len(attempts) == 1 else b"original")
        if len(attempts) == 1:
            raise ValueError("source drift")
        return life.native_pins

    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m.baseline, "guard_sources", guard)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", stderr="", returncode=0)
    )
    with pytest.raises(ValueError, match="source drift"):
        life.stop()
    first = (tmp_path / "cleanup-phase1-0000.json").read_bytes()
    life.stop()
    assert (attempts[0] / "actual.py").read_bytes() == b"changed"
    assert (attempts[1] / "actual.py").read_bytes() == b"original"
    assert (tmp_path / "cleanup-phase1-0000.json").read_bytes() == first
    assert (tmp_path / "cleanup-phase1-0001.json").exists()
    assert life.phase is None


def test_zombie_only_remnant_passes_with_recorded_roster(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)
    events = []

    def killpg(pid, sig):
        events.append(sig)
        if sig == 0:
            return  # group still exists (terminated-but-unreaped members)

    clock = {"now": time.monotonic()}
    monkeypatch.setattr(m.time, "monotonic", lambda: (clock.__setitem__("now", clock["now"] + 30)
                                                      or clock["now"]))
    life.deadline = clock["now"] + 1_000_000
    life.platform_deadline = clock["now"] + 2_000_000
    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m, "group_member_states", lambda pgid: ([234, 235], []))
    monkeypatch.setattr(m.baseline, "guard_sources", lambda *a: life.native_pins)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", stderr="", returncode=0)
    )
    life.stop()
    assert life.server is None and life.phase is None
    evidence = json.loads((tmp_path / "cleanup-phase1-0000.json").read_bytes())
    assert evidence["group_killed"]
    assert evidence["terminated_unreaped_members"] == [234, 235]
    assert list(tmp_path.glob("gpu-idle-*.json"))


def test_live_member_after_kill_still_fails(monkeypatch, tmp_path):
    m = module(monkeypatch)
    life = bare(m, tmp_path)

    def killpg(pid, sig):
        if sig == 0:
            return

    clock = {"now": time.monotonic()}
    monkeypatch.setattr(m.time, "monotonic", lambda: (clock.__setitem__("now", clock["now"] + 30)
                                                      or clock["now"]))
    life.deadline = clock["now"] + 1_000_000
    life.platform_deadline = clock["now"] + 2_000_000
    monkeypatch.setattr(m.os, "killpg", killpg)
    monkeypatch.setattr(m, "group_member_states", lambda pgid: ([], [236]))
    monkeypatch.setattr(m.baseline, "guard_sources", lambda *a: life.native_pins)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", stderr="", returncode=0)
    )
    with pytest.raises(RuntimeError, match="owned descendants remain"):
        life.stop()
    assert life.server is not None  # ownership never cleared on failure
    evidence = json.loads((tmp_path / "cleanup-phase1-0000.json").read_bytes())
    assert evidence["group_killed"] is False


def test_prefill_only_request_tolerates_absent_verify_counter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    lc = importlib.import_module("eagle3_internal_capture_lifecycle")
    assert lc.verify_count_matches(None, [])
    assert lc.verify_count_matches(0, [])
    assert lc.verify_count_matches(3, [1, 2, 3])
    assert not lc.verify_count_matches(None, [1])
    assert not lc.verify_count_matches(2, [1, 2, 3])
    assert not lc.verify_count_matches(0, [1])
